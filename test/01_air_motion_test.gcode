; FluidNC DrawBot - air motion test
; Place the carriage so at least 80 mm in +X and 60 mm in +Y are available.
; Pen remains raised for the whole test.
G21
G90
G94
G1 Z0 F300
G4 P0.5

; 60 x 40 mm rectangle, clockwise
G1 X0 Y0 F1200
G1 X60 Y0 F1200
G1 X60 Y40
G1 X0 Y40
G1 X0 Y0

; Diagonals
G1 X60 Y40 F1200
G1 X0 Y40
G1 X60 Y0
G1 X0 Y0

; Return to the starting point with the pen raised
G1 Z0 F300
G1 X0 Y0 F1200
M2
