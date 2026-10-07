### 20 epoche con loss l1 e poi silogloss
per ora ho fatto 8 epoche e poi messo silogloss, ho anche cambiato da softplus a sigmoid default

### loss mista
```
# Sostituisci il calcolo della loss con questo:
loss_silog = criterion(pred, depth, mask)
loss_l1 = F.l1_loss(pred[mask], depth[mask])
# Il peso 0.1 su L1 aiuta a mantenere la scala corretta
loss = loss_silog + 0.1 * loss_l1
```

### learning rate più alto

### min height 0 dopo primo training

### sigmoide

### come evito che la rete predica tutto zero quando metto min height zero?

### abbassare loss grad a 0.1


## now
sto usando loss ufficiale poco modificata con prime epochs fatte con l1 e masked
relu
--> va ma niente di che

## now 2
sigmoide con * max height
silogloss
da 0 per 100 epoche e bs 20

## now 3 (4 maggio)
relu con nuova silogloss, valid mask include 0 in vkitti, min height 0
-> tutto 0 (anche se mettiamo min height 0.01)
cambio in softplus, cambio lr in *2
-> risultati mediocri, vedi 20260504_145246.log

## now 4 (4 maggio)
lascio softplus, lr * 10, min height 0, l1grad loss, riga 96 di vkitti include 0
-> tutto 0, passo a lr * 2

## now 5 (7 maggio)
transfer learning, lr 0.00002, silog

## now 6 (8 maggio)
tl, lr 0.00002, l1grad, tutto 0


come viene inizializzata la rete?