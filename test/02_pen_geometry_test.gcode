; FluidNC DrawBot - pen geometry test
; Expected work area: X=0..70 mm, Y=0..50 mm
; Default pen positions: up Z0, down Z-4. Adjust if necessary.
G21
G90
G94
G17

; Pen up and move to the first point
G1 Z0 F300
G4 P0.4
G1 X10 Y10 F1200

; Draw a 50 x 30 mm rectangle
G1 Z-4 F300
G4 P0.20
G1 X60 Y10 F900
G1 X60 Y40
G1 X10 Y40
G1 X10 Y10
G1 Z0 F300
G4 P0.20

; Draw both diagonals as separate strokes
G1 X10 Y10 F1200
G1 Z-4 F300
G4 P0.20
G1 X60 Y40 F900
G1 Z0 F300
G4 P0.20

G1 X10 Y40 F1200
G1 Z-4 F300
G4 P0.20
G1 X60 Y10 F900
G1 Z0 F300
G4 P0.20

; Draw a 20 mm diameter circle centered at X35 Y25
G1 X45 Y25 F1200
G1 Z-4 F300
G4 P0.20
G2 X25 Y25 I-10 J0 F700
G2 X45 Y25 I10 J0
G1 Z0 F300
G4 P0.20

; Return to work origin
G1 X0 Y0 F1200
M2
