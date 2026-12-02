import json
from pathlib import Path
import sys
import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'label_export/pipeline'),str(ROOT/'label_export/joint_refit')]
from batched_mano_windows import optimize, window_model
from kb_alignment import RigidResidual, project, camera_parameters
from determinism.batched_fit import resolve
from determinism.solver_determinism import configure_torch


def test_rigid_kb_jacobian():
    from image_alignment import proj
    from render_masks import project_native
    rng=np.random.default_rng(193)
    views=[]
    for i in range(4):
        base=np.eye(4);cam=np.eye(4)
        cam[:3,:3]=Rotation.from_rotvec(rng.normal(0,.08,3)).as_matrix()
        cam[:3,3]=rng.normal(0,.02,3)
        rec=dict(T_base_camera=cam,T_base_cam0=base,K=np.array([[705,0,640],[0,720,400],[0,0,1]]),D=[.08,-.02,.012,-.001])
        points=rng.uniform(-.15,.15,(24,3))+[0,0,.65]
        uv=project(points,camera_parameters(rec))
        expected=project_native(torch.from_numpy(points)[None],[rec],1)[0][0].numpy()
        np.testing.assert_allclose(uv,expected,atol=1e-10,rtol=0)
        views.append(dict(X=points,uv=uv,rec=rec))
    residual=RigidResidual(views,np.mean(views[0]['X'],axis=0))
    for p in [np.zeros(6),rng.normal(0,.03,6)]:
        eps=1e-6
        numeric=np.stack([(residual(p+d)-residual(p-d))/(2*eps) for d in np.eye(6)*eps],axis=-1)
        assert np.max(np.abs(residual.jac(p)-numeric))<1e-6


def test_window_clipping_and_actual_mano_are_batch_independent():
    from fit_mano_sequence import import_mano,run_model
    configure_torch()
    device='cuda' if torch.cuda.is_available() else 'cpu'
    model=import_mano(ROOT/'third_party/MANO').load(model_path=str(ROOT/'models/mano'),is_rhand=True,use_pca=True,num_pca_comps=45,flat_hand_mean=False,batch_size=1).to(device)
    gen=torch.Generator().manual_seed(14)
    initial=[torch.randn((3,8,n),generator=gen).to(device)*.02 for n in [45,3,3]]
    def solve(n):
        def loss(p,o,t):
            _,j=window_model(run_model,model,torch.zeros((1,10),device=device),p,o,t)
            return j.reshape(len(p),-1).square().sum(1)*200
        return optimize([p[:n] for p in initial],loss,10,.0044,False)[0]
    first=solve(2)
    for other in [solve(3),solve(2)]:
        for p,q in zip(first,other):
            assert torch.equal(p,q[:2]),(p-q[:2]).abs().max().item()


def test_freeze_keeps_parameters_and_momentum_still():
    x=torch.ones((2,3,1))
    vals,steps=optimize([x],lambda p: p.square().mean((1,2))*torch.tensor([0.,1.]),102,.0001,True)
    assert steps==[100,102] and torch.equal(vals[0][0],x[0])


@pytest.mark.parametrize('name',['native_nokov_v4_legacy_wilor','native_nokov_v4_det','native_nokov_v4_det_fast'])
def test_previous_profiles_keep_candidate_off(name):
    p=json.loads((ROOT/'configs'/(name+'.json')).read_text())
    assert not any(resolve(p)['batched_fit'].values())


def test_b3_seed_and_downstream_input_contract():
    from unittest.mock import patch
    from tempfile import TemporaryDirectory
    from recordings import seed
    # Exercise the production seed dispatcher, then check the real consumers' input declarations.
    with TemporaryDirectory() as tmp:
        folder=Path(tmp); fake=folder/'align.json'
        fake.write_text(json.dumps({'source_nokov':tmp}))
        with patch.object(seed,'compatible_alignment',return_value=fake),patch.dict('os.environ',EGO_BATCH_SKIP_UNUSED_SEED_EXPORTS='1'),patch.object(seed.subprocess,'run') as runs:
            runs.return_value.returncode=0
            seed.execute(folder,folder/'placement.json')
        assert '--skip-export' in runs.call_args_list[0].args[0]
        assert '--stop-after-dense-align' in runs.call_args_list[1].args[0]
    legacy=ROOT/'label_export/pipeline/stages/legacy/solvers'
    source=(legacy/'cohort.py').read_text()+(legacy/'prepare.py').read_text()
    for item in ('context.json','selection/selection.json','skeleton/aligned_skeleton.npz','fit/final','dense/aligned','calibration','aligned'):
        assert item in source
    for file in [legacy/'cohort.py',legacy/'prepare.py',ROOT/'label_export/pipeline/v4/export.py']:
        assert 'optimized_stride4/dense/fit' not in file.read_text()
    driver=(ROOT/'label_export/run_joint_refit_recording.py').read_text()
    assert driver.index("run('dense_align'")<driver.index('if a.stop_after_dense_align:')<driver.index("run('dense_fit'")


def test_cohort_consumes_trimmed_seed(tmp_path,monkeypatch):
    """Run the real cohort preparation against a seed with no baseline export or dense fit."""
    import importlib.util
    from types import SimpleNamespace
    from unittest.mock import Mock
    solvers=ROOT/'label_export/pipeline/stages/legacy/solvers'
    seed=tmp_path/'optimized_stride4'
    stage=tmp_path/'cohort'
    case=SimpleNamespace(recording='rec',hands=('left', 'right'),stage=lambda _:stage,project=tmp_path,ego=ROOT,root=tmp_path,
                         optimized=seed,config={},params={'joint_limit_weight':.05,'min_markers_per_finger':3})
    monkeypatch.setitem(sys.modules,'case_settings',case)
    spec=importlib.util.spec_from_file_location('trimmed_seed_contract',solvers/'cohort.py')
    co=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(co)
    for name in ('context.json','selection/selection.json','skeleton/aligned_skeleton.npz'):
        p=seed/name;p.parent.mkdir(parents=True,exist_ok=True);p.touch()
    shared={k:np.array([1.]) for k in co.SHARED}
    for folder in ('calibration','aligned','fit/final','dense/aligned'):
        (seed/folder).mkdir(parents=True)
        for hand in co.HANDS:
            np.savez(seed/folder/(hand+'_pilot.npz'), **shared)
    def prepare_recording(opt,dst):
        import shutil
        for hand in co.HANDS:
            assert (opt/'calibration'/(hand+'_pilot.npz')).is_file()
        shutil.copytree(opt/'aligned',dst/'aligned')
    monkeypatch.setitem(sys.modules,'prepare',SimpleNamespace(prepare_recording=prepare_recording))
    def downstream(log,args):
        import shutil
        for name in ('--context','--selection','--skeleton','--calibrated','--source','--sdk-marker-gaps'):
            if name in args:
                assert Path(args[args.index(name)+1]).exists()
        dest=Path(args[args.index('--output')+1])
        dest.mkdir(parents=True)
        if args[0].name=='fit.py':
            shutil.copytree(seed/'fit/final',dest/'final')
        elif args[0].name=='sdk_marker_gaps.py':
            (dest/'marker_gaps.npz').touch()
        else:
            assert args[0].name=='dense_observations.py'
    monkeypatch.setattr(co,'run',downstream)
    co.prepare('rec')
    for hand in co.HANDS:
        with np.load(stage/'rec/aligned'/(hand+'_pilot.npz')) as data:
            assert set(data.files)==set(shared)
