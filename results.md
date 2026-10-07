## 280426_1807.pth

```log
 'bs': 4,
 'loss': 'l1grad',
 'lr': 5e-06,
 'max_depth': 100.0,
 'min_depth': 0.001,
 'multiplier_value': 10.0,
```

migliori mae e rmse, s1 e delta1 più bassi

s1=0.083337
delta1=0.178763
MAE=1.594657
rmse=3.061466

## 20260504_234117.pth

```log
 'bs': 20,
 'loss': 'l1grad',
 'lr': 2.5e-05,
 'max_depth': 100.0,
 'min_depth': 0.0,
 'multiplier_value': 2.0,
```
lascio softplus, lr * 10, min height 0, l1grad loss, riga 96 di vkitti include 0
migliori s1 e delta1, mae/rmse più alti

s1=0.169184
delta1=0.218751
MAE=2.057479
rmse=3.944638

## 280426_1807_200epochs_best.pth

poca differenza con 100 epoche in più rispetto al primo

s1=0.087414
delta1=0.185006
MAE=1.576526
rmse=3.040914

## 20260505_115105.pth

```log
 'bs': 4,
 'grad_weight': 0.1,
 'loss': 'l1grad',
 'lr': 5e-06,
 'max_depth': 100.0,
 'min_depth': 0.0,
 'multiplier_value': 2.0,
```

l1grad * 0.1, softplus

s1=0.123443
delta1=0.154562
MAE=2.651149
rmse=4.871512

## 20260506_110141

geminisilog con l1 a 1, relu, dsm traslato
-> dead relu

## 20260506_120827

```log
 'bs': 4,
 'loss': 'geminiSiLog',
 'lr': 5e-06,
 'max_depth': 100.0,
 'min_depth': 0.0,
 'multiplier_value': 10.0,
 ```

geminisilog con l1 a 0.1, last conv, clamp in giro

samples=694
s1=0.126497
delta1=0.271773
MAE=1.845476
rmse=3.276033

## 20260507_122024

transfer learning e fine tuning, tutto stock

```log
 'bs': 16,
 'epochs': 100,
 'grad_weight': 0.1,
 'img_size': 518,
 'local_rank': 0,
 'loss': 'silog',
 'lr': 2e-05,
 'max_depth': 100.0,
 'min_depth': 0.001,
 'multiplier_value': 1.0,
```
```log
 'bs': 16,
 'epochs': 50,
 'grad_weight': 0.1,
 'img_size': 518,
 'local_rank': 0,
 'loss': 'silog',
 'lr': 5e-06,
 'max_depth': 100.0,
 'min_depth': 0.001,
 'multiplier_value': 1.0,
```

s1,         delta1,     MAE,        rmse
0.091,      0.211,      2.068,      3.653

## 20260508_165113

transfer learning, lr 0.0002, l1grad
-> tutto 0
uguale anche con lr 2e-5

## 20260509_191144

full stock ma precaricando tutti i pesi, circa 20 epoche tl e 50 ft

```log
 'bs': 16,
 'epochs': 50,
 'grad_weight': 0.25,
 'img_size': 518,
 'local_rank': 0,
 'loss': 'silog',
 'lr': 0.0002,
 'max_depth': 100.0,
 'min_depth': 0.001,
 'multiplier_value': 1.0,
```

```log
 'bs': 16,
 'epochs': 50,
 'grad_weight': 0.25,
 'img_size': 518,
 'local_rank': 0,
 'loss': 'silog',
 'lr': 2e-05,
 'max_depth': 100.0,
 'min_depth': 0.001,
 'multiplier_value': 10.0,
```

s1,         delta1,        MAE,       rmse
0.087,      0.196,         2.335,     4.207