"""Summarize a JEV selector run: validation curve plot and a checkpoint-bound report."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from ego_bridge.training_runtime import file_sha256


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True,help='Selector run directory written by train_jev_full_ego.py')
    args=parser.parse_args();out=args.output.resolve()
    rows=[json.loads(s) for s in (out/'validation.jsonl').read_text().splitlines()]
    if not rows or any(not r.get('full_validation') or r['examples']<500 for r in rows):
        raise ValueError('A complete fixed validation curve with at least 500 examples is required')
    state=json.loads((out/'selector_selection.json').read_text());best_step=state['best_step']
    best=next(r for r in rows if r['step']==best_step)
    checkpoint=out/f'weights-{best_step:06d}.pt'
    if not checkpoint.exists():raise ValueError('Selected model has no published checkpoint')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4))
    ax.plot([r['epoch'] for r in rows],[r['pseudo_label_accuracy'] for r in rows],marker='o')
    ax.set(xlabel='Total training epochs',ylabel='Pseudo-label validation accuracy',
        title=f"JEV selector: fixed held-out validation set (n={rows[0]['examples']})",ylim=(0,1))
    ax.grid(alpha=.25);fig.tight_layout();fig.savefig(out/'validation_accuracy.png',dpi=180);plt.close(fig)
    completed=json.loads((out/'status.json').read_text())
    report=dict(schema='jev-selection-report-v1',completed=completed,best_validation=best,
        final_validation=rows[-1],validation_examples=rows[0]['examples'],
        selected_checkpoint=str(checkpoint),selected_checkpoint_sha256=file_sha256(checkpoint),
        validation_sha256=state['validation_sha256'],curve_sha256=file_sha256(out/'validation.jsonl'),
        curve=str(out/'validation_accuracy.png'),config=str(out/'run.json'),human_reviewed=False)
    (out/'selection_report.json').write_text(json.dumps(report,indent=2)+'\n')
    (out/'selection_report.md').write_text(
        '# JEV selector run summary\n\n'
        f"Fixed held-out pseudo-label validation set: {rows[0]['examples']} examples, all evaluated.\n\n"
        f"Best accuracy: {best['pseudo_label_accuracy']:.2%} at step {best_step}; "
        f"last accuracy: {rows[-1]['pseudo_label_accuracy']:.2%}.\n\n"
        f"Stop reason: {completed.get('reason')}; {completed['completed_epochs']:.1f} epochs in total.\n\n"
        '![Validation curve](validation_accuracy.png)\n\n'
        'Labels are automatic pseudo-labels, not human annotations.\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
