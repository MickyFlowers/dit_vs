bash ./run_dit.sh data.data_dir=/mnt/pfs/datasets/dit/251225-charge-sim/lmdb/ model=dit_small vae.checkpoint=/root/workspace/dit/outputs/vae/checkpoints/best.pt training.lr=1e-4 traning.epochs=200


bash run_vae.sh data.data_dir=/mnt/pfs/datasets/dit/251225-charge-sim/lmdb/ training.lr=4e-5 training.epochs=200