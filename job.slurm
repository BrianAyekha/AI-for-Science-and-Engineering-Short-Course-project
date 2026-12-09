#!/bin/bash
#SBATCH --job-name=ai4i_rf            # name shown in the queue
#SBATCH --output=logs/%x_%j.out       # standard output  (%x = job name, %j = job ID)
#SBATCH --error=logs/%x_%j.err        # error messages
#SBATCH --nodes=1                     # one node
#SBATCH --ntasks=1                    # one program
#SBATCH --cpus-per-task=4             # 4 CPU cores for the parallel grid search
#SBATCH --mem=4G                      # 4 GB of memory
#SBATCH --time=00:15:00               # maximum run time (hh:mm:ss)
##SBATCH --partition=PARTITION_NAME   # remove one # and use the partition shown in the KENET session

# --- Edit these lines to match the HPC environment shown in the KENET session ---
# module load python                  # if the system uses environment modules (check: module avail)
source ~/ml_env/bin/activate          # the virtual environment created in the README setup steps

cd "$SLURM_SUBMIT_DIR"                # run from the folder the job was submitted from
mkdir -p logs results

echo "Job $SLURM_JOB_ID started on $(hostname) at $(date)"
python train_rf_hpc.py
echo "Job finished at $(date)"
