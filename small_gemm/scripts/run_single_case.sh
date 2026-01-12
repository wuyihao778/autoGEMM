#!/bin/bash
set -e

tmp=`dirname $0`
PROJECT_ROOT=`cd $tmp/..; pwd`
cd ${PROJECT_ROOT}

M=$1
N=$2
K=$3
UNROLL=$4
NR=$5
ISA=${6:-${ISA:-neon}}
TOT_REPEAT=65536000000

REPEAT=`expr $TOT_REPEAT / $M / $N / $K`
if test $REPEAT -gt 1000000000
then
	REPEAT=1000000000
fi

python3 python/make_c_file_asm_isa.py --isa ${ISA} $M $N $K $UNROLL $NR $REPEAT
make -s ISA=${ISA}
./benchmark_kernel
