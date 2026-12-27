Aim of this package: provide tools to control broad error types in Selective Classification.

## Setup and Reproducing Results

* Clone the repository. 
* Create a Python virtual environment. 
* Install dependencies (see _/requirements.txt_)

```bash
pip install -r /path/to/your/local/repo/requirements.txt
```

To reproduce the main results, simply run the notebooks in the _/experiments/_ folder.
* All functions are defined in the _/python_scripts/_ folder.
* Supplementary analyses are provided in the _/other_ntbks/_ folder:
    - parameters impact on bound tightness (_params_impact_) 
    - runtime scaling with dataset size (_runtime_study_) 
    - comparison of our bounds to existing bounds from the literature (_eq11_bounds_) 
    - failure rate on held-out data (_failure_rate_control_)
    - failure rate on a population with known metrics (_known_population_)
    - completeness of Algorithm 2 under ranking violations (_completeness_)
    - FDR control with the conformal p-values of Jin & Candès (2023) (_conformal_p_values_)
* Trained models weights are in _/models_weights/_.

## Repository structure

```bash
repo/
├── requirements.txt      # Python dependencies
├── experiments/          # Core experiments
│   ├── CHEST/            # NIH ChestX-ray14 binary classification (consolidation detection)
│   │   ├── run_DenseNet.ipynb
│   │   ├── individual_control.ipynb
│   │   ├── joint_control.ipynb
│   │   └── sgp_set_densenet_SR # dataset with confidence, from run_DenseNet notebook
│   ├── CIFAR/           # CIFAR-10 binary classification (airplane detection)
│   │   ├── train_cnn.ipynb
│   │   ├── individual_control.ipynb
│   │   ├── joint_control.ipynb
│   │   └── sgp_set_{cnn,cnn_MCD} # dataset with confidence, from train_cnn notebook
│   ├── DIABETES/         # UCI Diabetes 130-US hospitals (30-day readmission prediction)
│   │   ├── train_trees.ipynb
│   │   ├── individual_control.ipynb
│   │   ├── joint_control.ipynb
│   │   └── sgp_set_tabular_SR # dataset with confidence, from train_trees notebook
│   └── WSI/              # Whole Slide Image (tumor detection) experiments
│       ├── train_cnn.ipynb
│       ├── individual_control.ipynb
│       ├── joint_control.ipynb
│       └── sgp_set_{cnn,cnn_MCD}
├── other_ntbks/          # Supplementary analyses
│   ├── params_impact.ipynb
│   ├── runtime_study.ipynb
|   ├── failure_rate_control.ipynb
│   ├── known_population.ipynb
│   ├── completeness.ipynb
│   ├── eq11_bounds.ipynb
│   ├── conformal_p_values.ipynb
│   ├── completeness_records # notebook results
|   ├── failure_rates # notebook results
│   └── known_population_failures # notebook results
├── python_scripts/       # Shared utility modules
│   ├── mcdropout.py      # Monte Carlo dropout
│   ├── sgp_utils.py      # SGP utilities
│   ├── preprocessing.py  # Data loading and preprocessing
│   ├── plotting.py       # Visualization
│   ├── math_utils.py     # Mathematical helper functions
│   ├── nb_setup.py       # Imports and paths shared by the notebooks
│   └── compare_linearization.py # Stratified vs linearized LTT bounds (Supp. E.5)
└── models_weights/       # Trained weights of the pytorch models used in the experiments/
    ├── cnn_cifar_binary_MCD_epoch9.pth
    └── cnn_wsi_binary_epoch4.pth
```

## Training 

CIFAR (CIFAR-10 binary classification: airplane vs. rest)
* Model: small CNN
* Training notebook:
    - experiments/CIFAR/train_cnn.ipynb

WSI (Whole Slide Image tumor classification)
* Model: small CNN
* Training notebook:
    - experiments/WSI/train_cnn.ipynb

CHEST (NIH ChestX-ray14 binary classification: consolidation vs. rest)
* Model: DenseNet-121 from _torchxrayvision_, pretrained on CheXpert (not trained by us, inference only)
* Inference notebook:
    - experiments/CHEST/run_DenseNet.ipynb
* Data: NIH images to download from https://nihcc.app.box.com/v/ChestXray-NIHCC

DIABETES (UCI Diabetes 130-US hospitals: 30-day readmission vs. rest)
* Model: gradient-boosted trees (scikit-learn _HistGradientBoostingClassifier_, predictions averaged over 5 seeds)
* Training notebook:
    - experiments/DIABETES/train_trees.ipynb
* Data: fetched automatically via _ucimlrepo_ (id 296) if no local CSV is found

Trained models weights are in the _/models_weights/_ folder.

## Experiments

__Individual metric control__
* _individual_control*.ipynb_ notebooks in _CIFAR/_, _WSI/_, _CHEST/_ and _DIABETES/_
__Joint metric control__
* _joint_control*.ipynb_ notebooks in _CIFAR/_, _WSI/_, _CHEST/_ and _DIABETES/_