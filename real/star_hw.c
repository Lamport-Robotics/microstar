// The real Microstar behind a Dyno program: fifteen servos and the gyro on one
// serial bus, and the keys of a terminal or the panel in a browser to steer it.
//
//     dyno build ../brain/star.dy star_hw.c     and then STAR_PORT=/dev/ttyS3 ./star
//
// Tried against robot.py here, which answers on the bus as the robot does. It
// has not run on the robot yet.
//
// One thread owns the bus. As soon as the program has said where all joints
// go it sends that, and just before the next round it asks everybody at once
// where they are. A second process watches the first: when that ends, however
// it ends, the robot sits down and lets go.
//
//     STAR_PORT   the serial port of the bus. Without it nothing moves
//     STAR_LEVEL  w,x,y,z: how the gyro board is turned on the trunk, from the
//                 robot's own calibration. run.sh fills it in
//     STAR_LOOK   set to anything: read everything, send nothing
//     STAR_TALK   the number of an open socket to panel.py: what it is asked comes
//                 in there, and how the robot is goes out
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>

#define ALL 15          // the joints of the program and, last, the beak
#define BEAK 14
#define GYRO 200        // the board with the gyro, on the same bus
#define ROUND 0.020     // the round of the program
#define EARLY 0.0065    // how long before it the bus is asked: the answers take 4 ms
#define ANSWER 0.015    // how long the bus has for them
#define EASE 2.0        // the first way from where it lies to standing
#define TURN 4096.0     // counts in a turn
#define PER_RAD (TURN / (2 * M_PI))

// registers of the servos
enum { GAINS = 21, TORQUE = 40, GOAL = 42, SHAPE = 41, SHAPE_LEN = 7, HERE = 56, HERE_LEN = 12 };

static const uint8_t ID[ALL] = {20, 21, 22, 23, 24, 30, 31, 32, 33, 10, 11, 12, 13, 14, 34};
static const double STAND[ALL] = {-0.0107378652, -0.073631078, -0.386563152, 0, 0.386563152, 0.411106855, 0.349747628, 0, 0,
                                  0.0107378652, 0.073631078, 0.386563152, 0, -0.386563152, 0};
// The way down when the program is gone, and with it the balance: three poses that
// gait/sit_search.py found, and the seconds to get to each. It stays in the last one
// when nothing holds it. It is made for the weight of Microstar's head.
static const double DOWN[3][ALL] = {
    {-0.011, -0.074, -0.822, 0.366, 0.948, -0.256, 0.73, 0, 0, 0.011, 0.074, 0.822, -0.366, -0.948, 0},
    {-0.011, -0.074, -0.444, 0.873, 0.717, -0.899, 0.376, 0, 0, 0.011, 0.074, 0.444, -0.873, -0.717, 0},
    {-0.011, -0.074, -0.325, 1.037, 1.501, -1.502, -0.095, 0, 0, 0.011, 0.074, 0.325, -1.037, -1.501, 0}};
static const double DOWN_IN[3] = {0.1, 0.12, 0.6};
static const double LOW[ALL] = {-26, -40, -110, -70, -83, -130, -90, -120, -17, -30, -26, -43, -74, -70, 0};
static const double HIGH[ALL] = {30, 26, 43, 74, 70, 55, 83, 120, 17, 20, 40, 110, 70, 83, 39};

struct look {
    double at[ALL], speed[ALL], turning[3], down[3], volts, hottest, when;
};

static int port = -1;
static bool look_only;
static double level[4] = {1, 0, 0, 0};
static pthread_mutex_t key = PTHREAD_MUTEX_INITIALIZER;     // for `last`, never held across a wait
static struct look last;
static atomic_uint looked;                  // counts the readings
static _Atomic double goal[ALL];            // where the program sends the joints, rad from standing
static atomic_uint told, sent;              // counts what was said, and what of it went out
static atomic_bool whole, awake, lost;
static unsigned given[2][ALL], given_body[4];
static bool opened;
static int watcher = -1;                    // the end of the pipe that tells the other process
static int talk = -1;                       // the socket to the panel

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static void nap(double s) {
    if (s <= 0) return;
    struct timespec t = {(time_t)s, (long)((s - floor(s)) * 1e9)};
    nanosleep(&t, NULL);
}

// ---- the bus -------------------------------------------------------------

static void put(const uint8_t *p, int n) {
    for (double end = now() + 0.02; n > 0 && now() < end;) {
        ssize_t k = write(port, p, (size_t)n);
        if (k > 0) p += k, n -= (int)k;
        else if (errno == EAGAIN || errno == EINTR) nap(0.0002);
        else return;
    }
}

// FF FF id length what ... checksum
static void say(uint8_t id, uint8_t what, const uint8_t *data, int n) {
    uint8_t p[256] = {0xff, 0xff, id, (uint8_t)(n + 2), what}, sum = 0;
    memcpy(p + 5, data, (size_t)n);
    for (int i = 2; i < 5 + n; i++) sum = (uint8_t)(sum + p[i]);
    p[5 + n] = (uint8_t)~sum;
    put(p, n + 6);
}

// Waits for one answer of `n` bytes from each of these ids. An answer of a
// wrong length, with a wrong sum or from somebody else is passed over.
static int hear(const uint8_t *id, int count, uint8_t *data, int n, double patience) {
    uint8_t in[1024];
    bool got[ALL + 1] = {false};
    int have = 0, heard = 0;
    for (double end = now() + patience; heard < count;) {
        while (have >= 6) {
            int size = in[3] + 4;
            if (in[0] != 0xff || in[1] != 0xff || in[2] == 0xff || in[3] < 2) size = 1;
            else if (have < size) break;
            else {
                uint8_t sum = 0;
                for (int i = 2; i < size; i++) sum = (uint8_t)(sum + in[i]);
                int who = 0;
                while (who < count && id[who] != in[2]) who++;
                if (sum != 0xff) size = 1;
                else if (who < count && size == n + 6 && !got[who]) {
                    memcpy(data + who * n, in + 5, (size_t)n);
                    got[who] = true;
                    heard++;
                }
            }
            have -= size;
            memmove(in, in + size, (size_t)have);
        }
        double left = end - now();
        if (heard == count || left <= 0) break;
        fd_set r;
        FD_ZERO(&r);
        FD_SET(port, &r);
        struct timeval t = {0, (int)(fmin(left, 0.002) * 1e6)};
        if (select(port + 1, &r, NULL, NULL, &t) <= 0) continue;
        ssize_t k = read(port, in + have, sizeof in - (size_t)have);
        if (k > 0) have += (int)k;
        else nap(0.001);        // a port that is gone says that it has something
    }
    return heard;
}

static bool ask(const uint8_t *id, int count, uint8_t from, uint8_t n, uint8_t *data, double patience) {
    uint8_t q[2 + ALL + 1] = {from, n};
    memcpy(q + 2, id, (size_t)count);
    tcflush(port, TCIFLUSH);
    say(0xfe, 0x82, q, 2 + count);
    return hear(id, count, data, n, patience) == count;
}

static void tell(const uint8_t *id, int count, uint8_t from, uint8_t n, const uint8_t *data) {
    uint8_t q[2 + ALL * 9] = {from, n};
    if (look_only) return;
    for (int i = 0; i < count; i++) {
        q[2 + i * (n + 1)] = id[i];
        memcpy(q + 3 + i * (n + 1), data + i * n, n);
    }
    say(0xfe, 0x83, q, 2 + count * (n + 1));
}

// The servos count the other way round, and 2048 is 0 rad.
static double angle_of(const uint8_t *p) { return -((p[0] | p[1] << 8) - TURN / 2) / PER_RAD; }

static void send_to(const double *rad) {
    uint8_t d[ALL * 2];
    for (int j = 0; j < ALL; j++) {
        double r = rad[j];
        if (!isfinite(r)) return;
        r = fmin(fmax(r, LOW[j] * M_PI / 180), HIGH[j] * M_PI / 180);
        int step = (int)lround(TURN / 2 - r * PER_RAD);
        d[2 * j] = (uint8_t)step, d[2 * j + 1] = (uint8_t)(step >> 8);
    }
    tell(ID, ALL, GOAL, 2, d);
}

static void turned(const double *q, const double *v, double *out) {
    double t[3] = {2 * (q[2] * v[2] - q[3] * v[1]), 2 * (q[3] * v[0] - q[1] * v[2]), 2 * (q[1] * v[1] - q[2] * v[0])};
    out[0] = v[0] + q[0] * t[0] + q[2] * t[2] - q[3] * t[1];
    out[1] = v[1] + q[0] * t[1] + q[3] * t[0] - q[1] * t[2];
    out[2] = v[2] + q[0] * t[2] + q[1] * t[1] - q[2] * t[0];
}

// Six bytes for how the board turns and six for how it lies: the four numbers
// of a turn without the largest one, 15 bits each. False while the board is
// still finding out.
static bool feel_it(const uint8_t *p, double *turning, double *down) {
    static const double mount[4] = {0.5, 0.5, 0.5, 0.5}, plumb[3] = {0, 0, -1};
    uint64_t bits = 0;
    for (int i = 0; i < 6; i++) bits |= (uint64_t)p[6 + i] << (8 * i);
    if (bits >> 47) return false;
    int most = (int)(bits >> 45 & 3), slot = 0;
    double q[4], rest = 1, v[3], w[3];
    for (int i = 0; i < 4; i++) {
        if (i == most) continue;
        int n = (int)(bits >> (15 * slot++) & 0x7fff);
        if (n & 0x4000) n -= 0x8000;
        q[i] = n / (16383.0 * M_SQRT2);
        rest -= q[i] * q[i];
    }
    if (rest < 0.2499) return false;
    q[most] = sqrt(rest);
    double back[4] = {q[0], -q[1], -q[2], -q[3]};
    turned(back, plumb, v);                         // down, as the board sees it
    turned(mount, v, w);
    turned(level, w, down);
    for (int i = 0; i < 3; i++) v[i] = (int16_t)(p[2 * i] | p[2 * i + 1] << 8) * 0.035 * M_PI / 180;
    turned(mount, v, w);
    turned(level, w, turning);
    return true;
}

static bool look(struct look *l) {
    uint8_t id[ALL + 1], d[(ALL + 1) * HERE_LEN];
    memcpy(id, ID, ALL);
    id[ALL] = GYRO;
    double begun = now();
    if (!ask(id, ALL + 1, HERE, HERE_LEN, d, ANSWER)) return false;
    l->volts = 99, l->hottest = 0;
    for (int j = 0; j < ALL; j++) {
        const uint8_t *p = d + j * HERE_LEN;
        int v = p[2] | p[3] << 8;
        if ((p[0] | p[1] << 8) >= TURN) return false;
        l->at[j] = angle_of(p);
        l->speed[j] = -(v & 0x8000 ? -(v & 0x7fff) : v) / PER_RAD;
        if (p[6]) l->volts = fmin(l->volts, p[6] * 0.1);
        l->hottest = fmax(l->hottest, p[7]);
    }
    l->when = begun + 0.002;
    return feel_it(d + ALL * HERE_LEN, l->turning, l->down);
}

// The torque of every servo, looked at again until it is so.
static bool power(bool on) {
    uint8_t d[ALL];
    if (look_only) return true;
    for (int again = 0; again < 5; again++) {
        memset(d, on, sizeof d);
        tell(ID, ALL, TORQUE, 1, d);
        nap(0.003);
        if (!ask(ID, ALL, TORQUE, 1, d, 0.04)) continue;
        bool all = true;
        for (int i = 0; i < ALL; i++) all = all && d[i] == on;
        if (all) return true;
    }
    return false;
}

// A servo left with a running time or a speed limit follows late, and the walk
// was trained with servos that don't. These three are gone after a power cut.
static bool shape(void) {
    static const uint8_t none[7] = {0};
    uint8_t d[ALL * SHAPE_LEN], gains[ALL * 3], zero[ALL * 4] = {0};
    if (!ask(ID, ALL, GAINS, 3, gains, 0.04)) return false;
    for (int j = 0; j < ALL; j++) {
        if (gains[3 * j] == 15 && !gains[3 * j + 1] && !gains[3 * j + 2]) continue;
        fprintf(stderr, "star: servo %d has the gains %d %d %d and not 15 0 0. Start the robot's own software once, it sets them.\n",
                ID[j], gains[3 * j], gains[3 * j + 1], gains[3 * j + 2]);
        return false;
    }
    if (look_only) return true;
    for (int again = 0; again < 5; again++) {
        tell(ID, ALL, SHAPE, 1, zero);
        tell(ID, ALL, SHAPE + 3, 4, zero);          // the goal between them stays
        nap(0.003);
        if (!ask(ID, ALL, SHAPE, SHAPE_LEN, d, 0.04)) continue;
        bool all = true;
        for (int j = 0; j < ALL; j++) all = all && d[j * 7] == 0 && !memcmp(d + j * 7 + 3, none, 4);
        if (all) return true;
    }
    fprintf(stderr, "star: the servos don't take their settings\n");
    return false;
}

// ---- what runs beside the program ----------------------------------------

// How the robot is, for the panel. When that is gone nobody can steer any more,
// so the program ends as it does with Ctrl+C.
static void tell_panel(const struct look *l, bool powered) {
    static double faces, before_that;
    static int turn;
    double up = -(l->turning[0] * l->down[0] + l->turning[1] * l->down[1] + l->turning[2] * l->down[2]);
    if (before_that) faces += up * fmin(l->when - before_that, 0.1);
    before_that = l->when;
    if (talk < 0 || turn++ % 2) return;
    char m[400];
    int n = snprintf(m, sizeof m, "%.1f %.0f %d %d %.4f %.4f %.4f %.4f", l->volts, l->hottest, powered, atomic_load(&awake), faces,
                     l->down[0], l->down[1], l->down[2]);
    for (int j = 0; j < BEAK; j++) n += snprintf(m + n, sizeof m - (size_t)n, " %.4f", l->at[j]);
    if (send(talk, m, (size_t)n, MSG_DONTWAIT) >= 0 || errno == EAGAIN || errno == ENOBUFS || errno == EINTR) return;
    close(talk);
    talk = -1;
    kill(getpid(), SIGINT);
}

static void *run_bus(void *arg) {
    (void)arg;
    double from[ALL], began = 0, next = now(), first = 0;
    unsigned seen = 0;
    for (;;) {
        // wait for the program, but not longer than until the next look
        while (atomic_load(&told) == seen && now() < next) nap(0.0003);
        unsigned t = atomic_load(&told);
        if (t != seen) {
            if (!first) first = now();
            // a rule that stops one joint says so alone, so nobody waits for the rest of the round
            if (atomic_exchange(&whole, false) || now() - first > 0.002) {
                struct look l;
                first = 0;
                pthread_mutex_lock(&key);
                l = last;
                pthread_mutex_unlock(&key);
                if (!began && atomic_load(&looked)) {
                    memcpy(from, l.at, sizeof from);
                    if (watcher >= 0 && write(watcher, "p", 1) != 1) atomic_store(&lost, true);
                    send_to(from);                  // hold on where it is, and only then with torque
                    if (!power(true)) {
                        fprintf(stderr, "star: the servos don't switch on\n");
                        atomic_store(&lost, true);
                    }
                    began = now();
                }
                if (began && !atomic_load(&lost)) {
                    double to[ALL], s = fmin((now() - began) / EASE, 1), x = s * s * (3 - 2 * s);
                    for (int j = 0; j < ALL; j++) to[j] = from[j] + (STAND[j] + (j == BEAK ? 0 : atomic_load(&goal[j])) - from[j]) * x;
                    send_to(to);
                    if (s >= 1) atomic_store(&awake, true);
                    next = now() + ROUND - EARLY;
                }
                atomic_store(&sent, t);
                seen = t;
            } else {
                nap(0.0003);
            }
            continue;
        }
        struct look l;
        double began_look = now();
        if (look(&l)) {
            pthread_mutex_lock(&key);
            last = l;
            pthread_mutex_unlock(&key);
            atomic_fetch_add(&looked, 1);
            tell_panel(&l, began && !look_only);
        }
        next = began_look + ROUND;
    }
    return NULL;
}

// Sits down and lets go. Runs in a process of its own once the program is gone.
static void sit(void) {
    struct look l;
    double from[ALL], to[ALL];
    nap(0.01);
    for (int again = 0; !look(&l); again++) {
        if (again == 20) {
            power(false);
            return;
        }
        nap(0.005);
    }
    memcpy(from, l.at, sizeof from);
    // one that lies already only folds its legs
    for (int k = l.down[2] < -0.9 ? 0 : 2; k < 3; k++) {
        int rounds = (int)lround(DOWN_IN[k] / ROUND);
        for (int i = 1; i <= rounds; i++) {
            double s = (double)i / rounds, x = s * s * (3 - 2 * s);
            for (int j = 0; j < ALL; j++) to[j] = from[j] + (DOWN[k][j] - from[j]) * x;
            send_to(to);
            nap(ROUND);
        }
        memcpy(from, DOWN[k], sizeof from);
    }
    nap(0.3);
    if (!power(false)) fprintf(stderr, "star: some servos did not let go. Switch the robot off\n");
}

static void watch_over(void) {
    int pipes[2];
    if (look_only || pipe(pipes) != 0) return;
    pid_t child = fork();
    if (child != 0) {
        close(pipes[0]);        // the other end stays open for as long as this process lives
        fcntl(pipes[1], F_SETFD, FD_CLOEXEC);
        watcher = pipes[1];
        return;
    }
    setsid();
    if (talk >= 0) close(talk);
    for (int s = 1; s < 32; s++) signal(s, SIG_IGN);
    close(pipes[1]);
    char c;
    bool powered = false;
    for (ssize_t n; (n = read(pipes[0], &c, 1)) != 0;) {
        if (n > 0) powered = true;
        else if (errno != EINTR) break;
    }
    if (powered) sit();         // a servo that is sent somewhere takes hold, so not one that had no power
    _exit(0);
}

static bool open_port(const char *path) {
    struct termios t;
    int fd = open(path, O_RDWR | O_NOCTTY | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0 || tcgetattr(fd, &t) != 0) return false;
    // the robot's own software takes the same lock. A robot that is still
    // sitting down needs a moment
    double end = now() + 4;
    while (flock(fd, LOCK_EX | LOCK_NB) != 0) {
        if (now() > end) {
            fprintf(stderr, "star: another program has the servos. sudo systemctl stop robotd\n");
            return false;
        }
        nap(0.1);
    }
    cfmakeraw(&t);
    t.c_cflag = (t.c_cflag & ~(tcflag_t)(CSTOPB | CRTSCTS)) | CLOCAL | CREAD;
    t.c_cc[VMIN] = 0, t.c_cc[VTIME] = 0;
#ifdef __linux__
    cfsetspeed(&t, B1000000);
#else
    cfsetspeed(&t, B38400);     // only the stand-in, and that has no speed
#endif
    if (tcsetattr(fd, TCSANOW, &t) != 0) return false;
    port = fd;
    return true;
}

static void begin(void) {
    if (opened) return;
    opened = true;
    look_only = getenv("STAR_LOOK") != NULL;
    if (getenv("STAR_TALK")) {
        talk = atoi(getenv("STAR_TALK"));
        fcntl(talk, F_SETFD, FD_CLOEXEC);
#ifdef SO_NOSIGPIPE
        setsockopt(talk, SOL_SOCKET, SO_NOSIGPIPE, &(int){1}, sizeof(int));
#endif
    }
    const char *path = getenv("STAR_PORT"), *turn = getenv("STAR_LEVEL");
    if (turn && *turn && sscanf(turn, "%lf,%lf,%lf,%lf", level, level + 1, level + 2, level + 3) != 4) {
        fprintf(stderr, "star: STAR_LEVEL is four numbers, w,x,y,z\n");
        return;
    }
    if (!path) {
        fprintf(stderr, "star: no port, so no robot. STAR_PORT=/dev/ttyS3\n");
        return;
    }
    if (!open_port(path)) {
        fprintf(stderr, "star: can't use %s: %s\n", path, strerror(errno));
        return;
    }
    struct look l;
    int again = 0;
    while (again < 50 && !look(&l)) again++, nap(0.02);
    if (again == 50 || !shape()) {
        fprintf(stderr, "star: %s\n", again == 50 ? "not every servo and the gyro answer" : "not started");
        return;
    }
    last = l;
    atomic_store(&looked, 1);
    watch_over();
    sigset_t all, old;
    pthread_t thread;
    sigfillset(&all);
    pthread_sigmask(SIG_SETMASK, &all, &old);
    if (pthread_create(&thread, NULL, run_bus, NULL) == 0) pthread_detach(thread);
    pthread_sigmask(SIG_SETMASK, &old, NULL);
}

// ---- the sensors and motors of robot.dy ----------------------------------

void dyno_taken(double seconds_ago);

static bool fresh(unsigned *mine, struct look *l) {
    begin();
    unsigned n = atomic_load(&looked);
    if (n == *mine) return false;
    *mine = n;
    pthread_mutex_lock(&key);
    *l = last;
    pthread_mutex_unlock(&key);
    double old = now() - l->when;
    if (old > 0.2) return false;
    dyno_taken(old);
    return true;
}

bool angle(int j, double *out) {
    struct look l;
    if (!fresh(&given[0][j], &l)) return false;
    *out = l.at[j];
    return true;
}

bool speed(int j, double *out) {
    struct look l;
    if (!fresh(&given[1][j], &l)) return false;
    *out = l.speed[j];
    return true;
}

bool turning(double out[3]) {
    struct look l;
    if (!fresh(&given_body[0], &l)) return false;
    memcpy(out, l.turning, sizeof l.turning);
    return true;
}

bool falling(double out[3]) {
    struct look l;
    if (!fresh(&given_body[1], &l)) return false;
    memcpy(out, l.down, sizeof l.down);
    return true;
}

bool battery(double *out) {
    struct look l;
    if (!fresh(&given_body[2], &l) || l.volts > 50) return false;
    *out = l.volts;
    return true;
}

bool hottest(double *out) {
    struct look l;
    if (!fresh(&given_body[3], &l)) return false;
    *out = l.hottest + 273.15;
    return true;
}

// True once it has come from where it lay to where the program wants it.
bool awake_yet(void) {
    begin();
    return atomic_load(&awake);
}

// Called from a signal handler too, so nothing in here but numbers and a wait.
void move(int j, double away) {
    if (port < 0) return;
    atomic_store(&goal[j], away);
    unsigned mine = atomic_fetch_add(&told, 1) + 1;
    if (j != BEAK - 1) return;
    atomic_store(&whole, true);
    // the process may be gone after the last joint of an `off`
    if (away == 0) {
        for (double end = now() + 0.03; (int)(atomic_load(&sent) - mine) < 0 && now() < end;) nap(0.0005);
    }
}

// ---- who steers it -------------------------------------------------------

static struct termios before;
static bool raw, asked_before;
static double want[3], want_until;      // forward m/s, left m/s, turn rad/s
static int act;
static double beat, beat_at, beat_pace, beat_until;    // of the music: how many, when that was, beats a second
#define AHEAD 0.1       // the servos are that late

static void as_before(void) {
    if (raw) tcsetattr(0, TCSANOW, &before);
}

static void steer(void) {
    if (!asked_before) {
        asked_before = true;
        if (isatty(0) && tcgetattr(0, &before) == 0) {
            struct termios t = before;
            t.c_lflag &= ~(tcflag_t)(ICANON | ECHO);        // Ctrl+C still ends it
            t.c_cc[VMIN] = 0, t.c_cc[VTIME] = 0;
            raw = tcsetattr(0, TCSANOW, &t) == 0;
            atexit(as_before);
        }
    }
    char c;
    while (raw && read(0, &c, 1) == 1) {
        static const struct { char key; double v[3]; } keys[] = {
            {'w', {0.25, 0, 0}}, {'s', {-0.1, 0, 0}}, {'a', {0, 0, 0.8}}, {'d', {0, 0, -0.8}},
            {'q', {0, 0.08, 0}}, {'e', {0, -0.08, 0}}, {'r', {0.2, 0, 0.6}}, {'t', {0.2, 0, -0.6}}, {'f', {0.4, 0, 0}}, {' ', {0, 0, 0}}};
        for (size_t i = 0; i < sizeof keys / sizeof *keys; i++) {
            if (c != keys[i].key) continue;
            memcpy(want, keys[i].v, sizeof want);
            want_until = now() + 0.6;       // a key that is held comes again before that
        }
        if (c >= '1' && c <= '4') act = c - '0';
        if (c == 'j') act = 4;
        if (c == 'b') act = 5;
        if (c == 'x') act = 6;
        if (c == 'v') act = 7;
        if (c == 'o') act = 8;
        if (c == 'z') act = 9;
        if (c == 'k') act = 10;
        if (c == 'l') act = 11;
        if (c == 'm') {                     // beats without a sound, twelve seconds of them
            beat = 0, beat_at = now(), beat_pace = 2, beat_until = beat_at + 12;
        }
    }
    // from the panel: "go forward left turn", "act number" or "beat number per-minute"
    char m[128];
    for (ssize_t n; talk >= 0 && (n = recv(talk, m, sizeof m - 1, MSG_DONTWAIT)) > 0;) {
        double v[3], n1, pace;
        int what;
        m[n] = 0;
        if (sscanf(m, "go %lf %lf %lf", v, v + 1, v + 2) == 3 && isfinite(v[0] + v[1] + v[2])) {
            memcpy(want, v, sizeof want);
            want_until = now() + 0.4;       // the panel says it again as long as a key is down
        } else if (sscanf(m, "act %d", &what) == 1 && what >= 1 && what <= 11) {
            act = what;
        } else if (sscanf(m, "beat %lf %lf", &n1, &pace) == 2 && isfinite(n1 + pace)) {
            if (n1 < 0 || pace < 60 || pace > 160) {
                beat_until = 0;
                continue;
            }
            // one that comes a little early or late on its way shouldn't make it jerk
            double t = now(), due = beat + (t - beat_at) * beat_pace;
            beat = t < beat_until && fabs(n1 - due) < 0.4 ? due + (n1 - due) * 0.25 : n1;
            beat_at = t, beat_pace = pace / 60, beat_until = t + 1.5;       // the page says it twice a second
        }
    }
}

static bool asked(int i, double *out) {
    steer();
    *out = now() < want_until ? want[i] : 0;
    return true;
}

bool ask_forward(double *out) { return asked(0, out); }
bool ask_left(double *out) { return asked(1, out); }
bool ask_turn(double *out) { return asked(2, out); }

bool ask_act(int64_t *out) {
    steer();
    if (!act) return false;
    *out = act;
    act = 0;
    return true;
}

bool ask_beat(double *out) {
    steer();
    double t = now();
    if (t >= beat_until) return false;
    *out = beat + (t + AHEAD - beat_at) * beat_pace;
    return true;
}
