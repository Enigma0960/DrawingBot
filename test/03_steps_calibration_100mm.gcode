; FluidNC DrawBot - 100 mm axis calibration moves
; Pen stays raised. Place a ruler/dial indicator before running.
; The file moves +100 X, returns, then +100 Y, then returns.
G21
G90
G94
G1 Z0 F300
G4 P0.5

G1 X100 Y0 F600
G4 P2
G1 X0 Y0 F600
G4 P2
G1 X0 Y100 F600
G4 P2
G1 X0 Y0 F600
M2
