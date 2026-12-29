"""Compare matched 4k schedules at each evaluation budget and separate their 90k starting points."""
from argparse import ArgumentParser
from pathlib import Path

try:
    from .audit import check, read
    from .factorial import COLUMNS, export
    from .series import ORIGINAL
except ImportError:
    from audit import check, read
    from factorial import COLUMNS, export
    from series import ORIGINAL

PROFILES = {**COLUMNS, 'combo_cap3':'cap3', 'combo_tiles':'tiles', 'combo_ctx':'context'}
ARMS = {
    'last': {'control', 'dense', 'dense_focus', 'dense_recover', 'micro', 'micro_focus', 'micro_recover',
             'dense_bag_tight', 'dense_bag_context', 'dense_bag_shift'},
    'f_dense_focus': {'dense_focus', 'dense', 'dense_recover', 'micro', 'micro_focus', 'micro_recover'}}
ARMS['last'].update(f'{teacher}_weight_{mode}_{branch}'
                    for teacher in ('dense','micro')
                    for mode in ('size','views','shuffled','sphere','views50')
                    for branch in ('cls','reg','both'))


def weight_pairs():
    for teacher in ('dense','micro'):
        def tag(mode, branch='both'):
            return teacher+'_weight_'+mode+'_'+branch
        for mode in ('size','views','shuffled','sphere','views50'):
            yield 'weight_'+mode, tag(mode), teacher+'_focus'
        for branch in ('cls','reg'):
            yield 'weight_'+branch, tag('views',branch), teacher+'_focus'
        yield 'view_position', tag('views'), tag('shuffled')
        yield 'view_evidence', tag('views'), tag('size')
        yield 'extra_geometry', tag('sphere'), tag('views')
        yield 'single_threshold', tag('views50'), tag('views')


PAIRS = (
    *weight_pairs(),
    ('extra_schedule', 'control', 'original90'),
    ('teacher', 'dense', 'control'),
    ('joint', 'dense_recover', 'control'),
    ('add_frames', 'dense_recover', 'dense'),
    ('add_crop', 'dense_focus', 'dense'),
    ('small_bag', 'dense_bag_tight', 'dense'),
    ('control_bag', 'dense_bag_shift', 'dense'),
    ('context_bag', 'dense_bag_context', 'dense'),
    ('bag_position', 'dense_bag_tight', 'dense_bag_shift'),
    ('bag_extent', 'dense_bag_context', 'dense_bag_tight'),
    ('zoom_teacher', 'micro', 'dense'),
    ('zoom_teacher', 'micro_focus', 'dense_focus'),
    ('zoom_teacher', 'micro_recover', 'dense_recover'),
    ('extra_schedule', 'next_dense_focus', 'crop90'),
    ('remove_crop', 'next_dense', 'next_dense_focus'),
    ('add_frames', 'next_dense_recover', 'next_dense'),
    ('joint', 'next_dense_recover', 'next_dense_focus'),
    ('zoom_teacher', 'next_micro', 'next_dense'),
    ('zoom_teacher', 'next_micro_focus', 'next_dense_focus'),
    ('zoom_teacher', 'next_micro_recover', 'next_dense_recover'),
    *(('starting_point', 'next_'+s, s) for s in ('dense', 'dense_focus', 'dense_recover')))


def experiments(base, plan):
    models = {'last': ('original90', ORIGINAL)}
    systems = {}
    for j in plan['queue']:
        key = j['id']
        col = PROFILES.get(j['profile'])
        folder = base/key
        if not col or not (folder/'audit.json').is_file() or not (folder/'collected.json').is_file():
            continue
        source, config = j['source'], j['config']
        done = read(folder/'done.json')
        check(done['job']==j and done['predictions_sha256']==read(folder/'audit.json')['predictions_sha256'],
              key+' stale output')
        if key == 'f_dense_focus':
            check(j['steps']==90000 and config=='fresh_dense_focus' and j['seed']==3407
                  and source=='soco' and col=='native', key+' wrong full training')
            row = 'crop90'
            models[key] = (row, done['checkpoint_sha256'])
        elif (j['action']=='train' and config in ARMS.get(source, set())
              and j['steps']==4000 and j['seed']==3407):
            check(col=='native' and models[source][1]==done['input_sha256'], key+' wrong starting point')
            row = ('next_' if source=='f_dense_focus' else '')+config
            models[key] = (row, done['checkpoint_sha256'])
        elif j['action']=='infer' and source in models:
            row, expected = models[source]
            check(done['input_sha256']==expected and j['seed']==3407, key+' different checkpoint or seed')
            if col=='native' and source!='last':
                check(done['predictions_sha256']==read(base/source/'done.json')['predictions_sha256'],
                      key+' reload changed predictions')
                continue
        else:
            continue
        check((row,col) not in systems, 'duplicate warm endpoint '+key)
        systems[row,col] = key
    return systems


def contrasts(systems):
    for (row, policy), key in systems.items():
        native = systems.get((row,'native'))
        for kind, candidate, reference in PAIRS:
            if row != candidate or (reference,policy) not in systems:
                continue
            other = systems[reference,policy]
            yield kind, row, reference, policy, {key:1, other:-1}
            origin = systems.get((reference,'native'))
            if policy!='native' and native and origin:
                yield kind+'_by_inference', row, reference, policy, {key:1, native:-1, other:-1, origin:1}
    for policy in sorted({k[1] for k in systems}):
        for kind, names in (
                ('teacher_by_weight', ('micro_weight_views_both','micro_focus','dense_weight_views_both','dense_focus')),
                ('cls_by_reg', ('micro_weight_views_both','micro_weight_views_cls','micro_weight_views_reg','micro_focus')),
                ('frames_by_start', ('next_dense_recover','next_dense','dense_recover','dense')),
                ('crop_by_start', ('next_dense_focus','next_dense','dense_focus','dense'))):
            if all((n,policy) in systems for n in names):
                yield kind, names[0], names[2], policy, {
                    systems[n,policy]:v for n,v in zip(names,(1,-1,-1,1))}


def run(base):
    plan = read(base/'plan.json')
    export(base,plan,experiments(base,plan),contrasts,prefix='warm_')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('base', type=Path)
    run(cli.parse_args().base)
