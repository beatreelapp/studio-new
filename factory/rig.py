"""The guest factory, second part: bones and moves for a 3D guest standing in a T-pose.

    python factory/rig.py in.glb out.glb      (needs Blender's Python module: pip install bpy==4.2.0, Python 3.11)

1. Takes the skeleton and the moves of the Quaternius Universal Animation Library (CC0, factory/anims/).
2. Turns the guest to face the same way as the skeleton (its toes point forward).
3. Stretches the skeleton and its mannequin to the guest: same arm span, same arm height (T-pose).
4. Copies the mannequin's skin weights onto the guest, from the nearest point of the mannequin.
5. Saves the guest with the skeleton and only the moves the game uses.
"""
import math
import os
import sys

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
ANIMS = os.path.join(HERE, 'anims')
KEEP = ['Walk_Loop', 'Jog_Fwd_Loop', 'Sprint_Loop', 'Idle_Loop', 'Idle_Talking_Loop', 'Dance_Loop', 'Crouch_Fwd_Loop',
        'Punch_Jab', 'Zombie_Walk_Fwd_Loop', 'Zombie_Idle_Loop', 'Zombie_Scratch', 'Idle_No_Loop', 'Idle_TalkingPhone_Loop']


def imported(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    return [o for o in bpy.data.objects if o not in before]


def world_verts(o):
    m = o.matrix_world
    return [m @ v.co for v in o.data.vertices]


def select(*objs):
    bpy.ops.object.select_all(action='DESELECT')
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]


def main(inp, out):
    bpy.ops.wm.read_factory_settings(use_empty=True)

    # the skeleton, its mannequin and its moves; the second library only adds moves (same bone names)
    lib = imported(os.path.join(ANIMS, 'UAL1_Standard.glb'))
    arm = next(o for o in lib if o.type == 'ARMATURE')
    man = max((o for o in lib if o.type == 'MESH'), key=lambda o: len(o.data.vertices))
    for o in imported(os.path.join(ANIMS, 'UAL2_Standard.glb')):
        bpy.data.objects.remove(o, do_unlink=True)
    for o in lib:
        if o not in (arm, man):
            bpy.data.objects.remove(o, do_unlink=True)
    arm.data.pose_position = 'REST'

    # the guest as one mesh, its transforms applied, feet on the ground
    parts = [o for o in imported(inp) if o.type == 'MESH']
    if not parts:
        raise RuntimeError('no mesh in ' + inp)
    for o in parts:
        mw = o.matrix_world.copy()
        o.parent = None
        o.matrix_world = mw
    select(*parts)
    if len(parts) > 1:
        bpy.ops.object.join()
    guest = bpy.context.view_layer.objects.active
    guest.name = 'Guest'
    for m in list(guest.modifiers):   # a guest rigged before comes with its old skeleton: start clean
        guest.modifiers.remove(m)
    for o in list(bpy.data.objects):
        if o.type == 'EMPTY' or (o.type == 'ARMATURE' and o is not arm):
            bpy.data.objects.remove(o, do_unlink=True)
    select(guest)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    guest.vertex_groups.clear()
    guest.rotation_mode = 'XYZ'   # glTF objects come in with quaternions, which would ignore the turns below

    vs = [v.co.copy() for v in guest.data.vertices]
    # in a T-pose the arms are the widest thing: if they lie along Y the guest faces sideways, so turn it a quarter
    if max(v.y for v in vs) - min(v.y for v in vs) > 1.15 * (max(v.x for v in vs) - min(v.x for v in vs)):
        guest.rotation_euler[2] = math.pi / 2
        bpy.ops.object.transform_apply(rotation=True)
        vs = [v.co.copy() for v in guest.data.vertices]
        print('turned the guest a quarter: it was facing sideways')
    zs = [v.z for v in vs]
    lo, hi = min(zs), max(zs)
    H = hi - lo

    # facing: the toes stick out in front of the shins. The skeleton looks towards -Y (glTF +Z)
    toes = [v.y for v in vs if v.z < lo + 0.04 * H]
    shins = [v.y for v in vs if lo + 0.08 * H < v.z < lo + 0.16 * H]
    if toes and shins and sum(toes) / len(toes) > sum(shins) / len(shins):
        guest.rotation_euler[2] = math.pi
        bpy.ops.object.transform_apply(rotation=True)
        vs = [v.co.copy() for v in guest.data.vertices]
        print('turned the guest round: it was facing backwards')

    xs, ys = [v.x for v in vs], [v.y for v in vs]
    guest.location = (-(min(xs) + max(xs)) / 2, -(min(ys) + max(ys)) / 2, -lo)
    bpy.ops.object.transform_apply(location=True)
    vs = [v.co.copy() for v in guest.data.vertices]
    span = max(v.x for v in vs) - min(v.x for v in vs)
    tips = [v.z for v in vs if abs(v.x) > 0.42 * span]   # the hands: in a T-pose they are the far ends, at arm height
    arm_h = sum(tips) / len(tips) if tips else 0.79 * H

    mv = world_verts(man)
    m_span = max(v.x for v in mv) - min(v.x for v in mv)
    m_tips = [v.z for v in mv if abs(v.x) > 0.42 * m_span]
    m_arm_h = sum(m_tips) / len(m_tips)
    sx, sz = span / m_span, arm_h / m_arm_h
    print(f'guest: height {H:.3f}, arm span {span:.3f}, arms at {arm_h:.3f}; stretch x {sx:.3f}, z {sz:.3f}')

    # stretch the skeleton and its mannequin to the guest (the T-pose bones lie along the axes, so they keep their directions)
    arm.scale = (sx, (sx + sz) / 2, sz)
    select(arm, man)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

    # skin weights from the nearest point of the mannequin
    select(guest)
    dt = guest.modifiers.new('weights', 'DATA_TRANSFER')
    dt.object = man
    dt.use_vert_data = True
    dt.data_types_verts = {'VGROUP_WEIGHTS'}
    dt.vert_mapping = 'POLYINTERP_NEAREST'
    dt.layers_vgroup_select_src = 'ALL'
    dt.layers_vgroup_select_dst = 'NAME'
    bpy.ops.object.datalayout_transfer(modifier=dt.name)
    bpy.ops.object.modifier_apply(modifier=dt.name)
    bpy.ops.object.vertex_group_limit_total(group_select_mode='ALL', limit=4)
    bpy.ops.object.vertex_group_normalize_all(group_select_mode='ALL', lock_active=False)

    bpy.data.objects.remove(man, do_unlink=True)
    guest.parent = arm
    guest.matrix_parent_inverse = arm.matrix_world.inverted()
    guest.modifiers.new('skeleton', 'ARMATURE').object = arm
    arm.data.pose_position = 'POSE'

    # only the moves the game uses
    # the importer names them "<move>_Armature" (and ".001" for the second library); keep one of each, under its own name
    ad = arm.animation_data or arm.animation_data_create()
    for t in list(ad.nla_tracks):
        ad.nla_tracks.remove(t)
    seen = {}
    for a in sorted(bpy.data.actions, key=lambda a: a.name):
        base = a.name.split('.')[0]
        base = base[:-len('_Armature')] if base.endswith('_Armature') else base
        if base in KEEP and base not in seen:
            seen[base] = a
        else:
            bpy.data.actions.remove(a)
    for base, a in seen.items():
        a.name = base
        a.use_fake_user = True
        tr = ad.nla_tracks.new()
        tr.name = base
        tr.strips.new(base, 0, a)
    print('moves:', ', '.join(sorted(seen)))
    ad.action = None

    select(arm, guest)
    bpy.ops.export_scene.gltf(filepath=out, export_format='GLB', use_selection=True, export_animations=True,
                              export_animation_mode='ACTIONS', export_skins=True, export_morph=False, export_yup=True)
    print('rigged', out)


if __name__ == '__main__':
    args = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
    main(args[0], args[1])
    sys.stdout.flush()
    os._exit(0)   # Blender's module can crash while closing; the file is already saved
