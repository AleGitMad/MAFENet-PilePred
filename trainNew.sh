#!/bin/bash
now=$(date +"%Y%m%d_%H%M%S")

# Hyperparameters
EPOCHS=50
BS=16 # 16 nel primo training, 4 di base
GPUS=1 # Change this to the number of GPUs you have
LR=2e-5
# LR=0.000005 # lr 0.000005 * 5
# LR=0.00000017 # lr per riprendere da 100
ENCODER=vitl
DATASET=vkitti # hypersim or vkitti
IMG_SIZE=518
MIN_DEPTH=0.001
MAX_DEPTH=100.0
PRETRAINED=/home/dev/MAFENet/checkpoints/depth_anything_v2_${ENCODER}.pth
# SAVE_PATH=/home/dev/MAFENet/output/dfc19
SAVE_PATH=/data/waste/volume-estimation/output/dfc19
MULTIPLIER_VALUE=10.0
GRAD_WEIGHT=0.25

export CUDA_VISIBLE_DEVICES=1 #seleziona gpu1

mkdir -p $SAVE_PATH
mv $SAVE_PATH/*.0 $SAVE_PATH/old/

# --- LOGICA DI RESUME AUTOMATICO ---
CHECKPOINT_FILE="$SAVE_PATH/models/tl2/best.pth"
# CHECKPOINT_FILE="$SAVE_PATH/models/290426_1656_8epochs.pth"
RESUME_ARG=""

if [ -f "$CHECKPOINT_FILE" ]; then
    echo "--------------------------------------------------------"
    echo "Checkpoint trovato! Riprendo il training da: $CHECKPOINT_FILE"
    echo "--------------------------------------------------------"
    RESUME_ARG="--resume-from $CHECKPOINT_FILE"
    
    # Se riprendi, potresti voler spostare i vecchi eventi di Tensorboard 
    # per non sovrapporre i grafici, oppure lasciarli per vederli continuati.
    # Se vuoi pulire Tensorboard ad ogni ripartenza (non consigliato se vuoi continuità):
    # mv $SAVE_PATH/events.out.tfevents.* $SAVE_PATH/old/ 2>/dev/null
else
    echo "--------------------------------------------------------"
    echo "Nessun checkpoint trovato. Inizio nuovo training."
    echo "--------------------------------------------------------"
    # Se è un nuovo training, puliamo i vecchi log di tensorboard (i file .0)
    mv $SAVE_PATH/*.0 $SAVE_PATH/old/ 2>/dev/null
fi

torchrun --nproc_per_node=$GPUS \
    --master_port=20596 \
    trainnew.py \
    --epochs $EPOCHS \
    --encoder $ENCODER \
    --bs $BS \
    --lr $LR \
    --save-path $SAVE_PATH \
    --dataset $DATASET \
    --img-size $IMG_SIZE \
    --min-depth $MIN_DEPTH \
    --max-depth $MAX_DEPTH \
    --pretrained-from $PRETRAINED \
    --grad-weight $GRAD_WEIGHT \
    --loss 'silog' \
    --multiplier-value $MULTIPLIER_VALUE \
    $RESUME_ARG \
    --start-epoch 0 \
    2>&1 | tee -a $SAVE_PATH/logs/$now.log