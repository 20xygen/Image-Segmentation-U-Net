import argparse
import json
from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


matplotlib.use('Agg')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('histories', type=Path, nargs='+')
    parser.add_argument('--output', type=Path, default=Path('results/training.png'))
    args = parser.parse_args()
    fig, (loss_ax, iou_ax) = plt.subplots(1, 2, figsize=(10, 3.5), layout='constrained')
    for path in args.histories:
        history = json.loads(path.read_text(encoding='utf-8'))
        epochs = [row['epoch'] for row in history]
        run = path.parent.name
        loss_ax.plot(epochs, [row['train_loss'] for row in history], '.-', label=run)
        iou_ax.plot(epochs, [row['val_iou'] for row in history], '.-', label=run)
    loss_ax.set_title('Лосс на train')
    iou_ax.set_title('Средний IoU на val')
    for ax in (loss_ax, iou_ax):
        ax.set_xlabel('Эпоха')
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.25)
        ax.legend()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    main()
