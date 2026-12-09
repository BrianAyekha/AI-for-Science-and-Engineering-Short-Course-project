# Week 11: Running a Machine Learning Job on HPC

**Project:** Early fault detection in hospital electromechanical equipment (infant warmer case study)
**Author:** Brian Ayekha Mwangala
**HPC system:** KENET HPC (see the session notes for the host name and scheduler details)

## 1. What the job does
`train_rf_hpc.py` trains a Random Forest to predict `Machine failure` on the AI4I 2020 dataset (UCI id 601).
It tries 18 hyperparameter settings with 5-fold cross-validation (90 model fits), evaluates the best model on a
held-out test set, and saves `results/metrics.json` and the trained model. The 90 fits are independent, so they
run in parallel on the CPU cores the scheduler allocates.

## 2. Files in this folder
| File | Purpose |
|---|---|
| `prepare_data.py` | Downloads the dataset and saves `ai4i2020.csv` (run where there is internet) |
| `train_rf_hpc.py` | The ML program that runs on the HPC |
| `job.slurm` | The job file (resource request and commands) for the Slurm scheduler |
| `requirements.txt` | Python packages |
| `logs/` | Job output and error files (add yours as evidence) |
| `results/` | `metrics.json` produced by the job |

## 3. Steps I followed
> Replace the host name and paths with the ones from the KENET session. If the scheduler is not Slurm,
> the job file needs the equivalent directives for that scheduler.

```bash
# 1. Log in
ssh YOUR_USERNAME@HPC_HOST_NAME

# 2. Create a project folder and go into it
mkdir -p ~/ai4i_job && cd ~/ai4i_job

# 3. Copy the files from my computer (run this on my computer, not on the HPC)
scp train_rf_hpc.py prepare_data.py job.slurm requirements.txt ai4i2020.csv YOUR_USERNAME@HPC_HOST_NAME:~/ai4i_job/

# 4. Set up the Python environment (once, on the login node)
# module load python            # only if the session showed modules (check with: module avail)
python3 -m venv ~/ml_env
source ~/ml_env/bin/activate
pip install -r requirements.txt

# 5. Submit the job
sbatch job.slurm                # prints: Submitted batch job <JOB_ID>

# 6. Check the status
squeue -u $USER                 # PD = pending, R = running; the job disappears when finished
sacct -j <JOB_ID> --format=JobID,State,Elapsed,MaxRSS,AllocCPUS   # resources actually used

# 7. When it has finished, read the output
cat logs/ai4i_rf_<JOB_ID>.out
cat results/metrics.json
```
`ai4i2020.csv` is prepared on a machine with internet using `python prepare_data.py`, because compute nodes
often have no internet access.

## 4. Computing resources requested
| Resource | Requested | Why |
|---|---|---|
| Nodes / tasks | 1 node, 1 task | The program runs on a single machine |
| CPU cores | 4 (`--cpus-per-task=4`) | The grid search has 90 independent model fits that can run in parallel, so 4 cores make it about 4 times faster than 1 core |
| Memory | 4 GB (`--mem=4G`) | The dataset is small (10,000 rows), so a few GB is plenty. Asking for less leaves more resources for other users |
| Time limit | 15 minutes | The job finished well within this in testing. A realistic limit helps the scheduler and stops a stuck job from holding resources |
| GPU | None | Random Forests do not use GPUs |

*(Update this table if your final job file differs from these values.)*

## 5. Evidence of successful execution
*(Add your own evidence here before submitting.)*
- `squeue` / `sacct` screenshot showing the job state `COMPLETED`: `<add screenshot>`
- Job output file `logs/ai4i_rf_<JOB_ID>.out` ending with `JOB COMPLETED SUCCESSFULLY`: `<add file>`
- Results: `results/metrics.json`
- Job ID: `<JOB_ID>` | Node: `<node name from the output>` | Run time: `<seconds from the output>`

## 6. How running on HPC differs from Colab or my own computer
| | Colab / my computer | HPC cluster |
|---|---|---|
| Starting a program | Run it immediately in a notebook or terminal | Write a job file and submit it to a **scheduler**, which runs it when resources are free (the job may wait in a queue) |
| Interaction | Interactive: results appear as each cell runs | **Batch**: the job runs unattended, and the output is written to files that I read afterwards |
| Resources | Fixed by the session or by my machine | I **request** a specific number of CPUs, memory and time, and the scheduler allocates them |
| Sharing | One user on one machine or virtual machine | Many users share the cluster, so the scheduler makes the use fair |
| Scale | Limited, and Colab sessions can disconnect | Many cores, large memory and long runs are possible |
| Software | I install packages in the notebook | A shared system: I use a virtual environment or modules in my own folder, without admin rights |
| Internet | Normally available | Often only on the login node, so data must be copied before the job |
| Files | Temporary in Colab | A persistent home or project folder |

## 7. Notes
- The data is synthetic (milling machine), so the results demonstrate the workflow, not performance on infant warmers.
- No passwords or keys are stored in this repository.
