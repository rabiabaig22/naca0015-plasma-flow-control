#!/bin/bash
# usage: scripts/run_xfoil.sh <Ncrit> <outfile>
unset DISPLAY
rm -f "$2"
xfoil << EOT > /dev/null 2>&1
PLOP
G F

NACA 0015
OPER
VISC 150000
MACH 0
ITER 500
VPAR
N $1

PACC
$2

ASEQ 0 14 2

QUIT
EOT
