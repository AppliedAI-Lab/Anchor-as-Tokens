# Data

Download PEMS03/04/07/08 from [STD-PLM](https://github.com/Hyheng/STD-PLM) and place them as

```
data/traffic/PEMS08/PEMS08.npz
data/traffic/PEMS08/PEMS08.csv
data/traffic/PEMS03/PEMS03.txt   # PEMS03 only: sensor id list
```

The window cache and the spatial-anchor database are written next to the `.npz` file
(`<key>_datasets.pt`) on the first run and reused afterwards.
