#!/bin/bash
#SBATCH --job-name=extra-e3
#SBATCH --output=extra-e3-out-%j.txt
#SBATCH --error=extra-e3-err-%j.txt
#SBATCH --ntasks=1
#SBATCH --qos=1gpu
#SBATCH --partition=dgx-a100
#SBATCH --gpus=1
#SBATCH --time=12:00:00

INSTANCE_NAME=extra-e3
SIF_FILENAME=/srv/images/python_3.12.9.sif
export SINGULARITY_TMPDIR=$HOME/temp
singularity instance start --nv -f -w $SIF_FILENAME $INSTANCE_NAME
singularity exec instance://$INSTANCE_NAME bash -c "source /root/.env-extra/bin/activate && cd /root/thesis-experiment && python extra/run_extra.py"
singularity instance stop $INSTANCE_NAME
