"""Evaluate frozen CLIP controls on the final geometry and scale-corrected boxes."""
from argparse import ArgumentParser
from pathlib import Path

try:
    from .visual_replay import DEFAULT, run
except ImportError:
    from visual_replay import DEFAULT, run


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--recipe',type=Path,default=DEFAULT.parent/'visual_scales.json')
    cli.add_argument('--only',nargs='+')
    cli.add_argument('--recheck',action='store_true')
    args = cli.parse_args()
    run(args.root,args.recipe,'scale',only=args.only,complete=not args.only,recheck=args.recheck,
        export_methods=('tangent','joint','joint50','base','proxy'))
