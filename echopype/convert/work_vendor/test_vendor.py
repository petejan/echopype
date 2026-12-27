import ast
from pathlib import Path
import numpy as np
import xarray as xr
source=ast.parse(Path('/mnt/data/work_vendor/set_groups_ek80.py').read_text())
cls=next(n for n in source.body if isinstance(n,ast.ClassDef) and n.name=='SetGroupsEK80')
fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='set_vendor_beam_groups')
fn.decorator_list=[]
ns={'xr':xr,'List':list}
exec(compile(ast.Module(body=[fn],type_ignores=[]),'<vendor>','exec'),ns)
root=xr.Dataset({'gain_correction':(('channel','pulse_length_bin'),[[1,2],[3,4]]),
                 'WBT_deci_fac':(('channel','filter_time'),[[1],[2]]),
                 'config_xml':((),'<xml/>')},
                coords={'channel':['A','B'],'pulse_length_bin':[0,1],'filter_time':[0]})
beams=[xr.Dataset({'transmit_type':('ping_time',['CW','CW']),
                   'sample_interval':('ping_time',[0.000064,0.000064])},
                  coords={'channel':'A','ping_time':[1,2]}),
       xr.Dataset({'transmit_type':('ping_time',['LFM']),
                   'sample_interval':('ping_time',[0.000128])},
                  coords={'channel':'B','ping_time':[3]})]
out=ns['set_vendor_beam_groups'](None,root,beams)
assert list(out)==['Vendor_specific/Beam_group1','Vendor_specific/Beam_group2']
assert all('channel' not in ds.dims for ds in out.values())
assert out['Vendor_specific/Beam_group1']['gain_correction'].values.tolist()==[1,2]
assert out['Vendor_specific/Beam_group2']['WBT_deci_fac'].values.tolist()==[2]
assert 'config_xml' not in out['Vendor_specific/Beam_group1']
print('Vendor subgroup tests passed')
