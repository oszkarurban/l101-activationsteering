### Setup the Environment
Run

```bash
conda env create -f environment.yml
```

and actiavte by running

```
conda activate l101
```

### Experiments
For running end-to-end steering experiment run 

```
python script/experiment_multistyle.py --model phi3 --data myt
```

### Data
Datasets will be created in ./data/processed/

### Visualization
Source code for running visualization resides in ./results/visualize

After acquiring results run ```python analysis.py``` to see heatmap for optimal layer-alpha analysis. 