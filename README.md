**Create the virtual environment in your home directory (or another ext4-compatible location):

python3 -m venv ~/oak_venv

**Activate it:

source ~/oak_venv/bin/activate

** Install packages

pip install -r requirements.txt

** Example Usage

## Goal: Load a small CSV, show default head(5)/tail(5)

$ python docloader.py sample_data/Iris.csv 

## Goal: Load all sheets, show head(3)/mid(2)/tail(3) for each sheet

$ python docloader.py sample_data/Multiple_Tables.xlsx --n_head 3 --n_mid 2 --n_tail 3

## Goal: Load ODS file, skip first row, show a random sample of 4 films

python docloader.py sample_data/Rotten_Tomatoes_Movies3.ods --skiprows 1 --n_random 4

## Goal: Extract tables and images, show table heads

python docloader.py sample_data/data.pdf \
    --extract_images --ext_img_folder images \
    --n_head 4

## Pre process module basic usage on a CSV
python pre_process.py --file_path sample_data/Iris.csv --index_col_name ID

# Two‑sided trimming at 5% each tail (α=0.1)
python pre_process.py --file_path data.csv --alpha 0.1

# Left‑only trimming at 10%
python pre_process.py --file_path data.csv --alpha 0.1 --tail left

# Right‑only trimming at 2.5%
python pre_process.py --file_path data.csv --alpha 0.025 --tail right

**Good to know : )

"OAK", symbolizes: Strength, Growth, Endurance, Deep roots in data
D.A.T.A. — Distributed Analytics & Tensor Architecture

A.C.O.R.N. — Analytics Core for Organized Research & Navigation

T.R.E.E. — Tools for Research, Exploration, and Experimentation
