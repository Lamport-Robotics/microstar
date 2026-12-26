# Microstar

A small walking robot with Instar's head. About 29 cm tall, 15 motors, made by Lamport Robotics.

This repository starts with the head. These are the files being printed. Small changes may still follow.

## Head

`head/` holds the head as eight printable files. Units are millimetres and every part already lies the way it prints.

| File | Colour | Material | About |
|---|---|---|---|
| `1_body_dark-grey_PETG.stl` | dark grey | PETG | 135 g |
| `2A_white-panels_print-flat.stl` (3 pieces) | white | PETG | 48 g |
| `2B_white-strips.stl` (2 pieces) | white | PETG | 8 g |
| `3_visor_glossy-black_PETG.stl` | glossy black | PETG | 8 g |
| `4_eyes-and-line_orange_PETG.stl` | orange | PETG | 1 g |
| `5_ears_light-grey_PETG.stl` | light grey | PETG | 2 g |
| `6_camera-bracket_black_PETG.stl` | black | PETG | 4 g |
| `7_antennas_black_TPU.stl` | black | TPU, about 95A | 4 g |

### Printing

- Layer height 0.16 to 0.20 mm, 4 walls, 30% infill. File 6 at 100% infill.
- Keep the orientation in the files. File 1 prints upside down, roof on the bed.
- File 2A lays the three big panels down, outer face up, on supports. Printed standing, they came off the bed.
- File 2B stands the two strips on their flat lower edge.
- Supports where needed, none inside the screw holes.
- Walls are 1.2 to 1.6 mm and print solid. The honeycomb holes in file 1 are intended.
- Do not scale the parts. The screw holes are 2.76 mm.

The panels, visor, eyes, ears and antennas go on last. Pins on their backs show where each one sits.
