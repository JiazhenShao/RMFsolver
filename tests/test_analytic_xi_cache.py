"""Cache safety and interpolation checks independent of the EOS implementation."""
import importlib
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
from scipy.optimize import brentq

DIRECTORY=Path(__file__).resolve().parents[1]/'new_paper_calculations/26-10-26/xi_fit'

class XiCacheTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue((DIRECTORY/'xi_cache.py').exists(),'Reusable xi cache is not implemented')
        sys.path.insert(0,str(DIRECTORY))
        self.cache=importlib.import_module('xi_cache')

    def ray(self, valid=None):
        rho=np.linspace(.1,1,10)
        return dict(theta=0.,rho=rho,a=.2+.3*rho,log_speed_factor=np.log(100)+3*rho,
                    valid=np.ones(10,dtype=bool) if valid is None else valid)

    def test_exact_xi_scaling_and_known_root(self):
        ray=self.cache.Ray(self.ray())
        for xi in (-.85,0,.75):
            r=.55
            expected=100*np.exp(3*r)/np.sqrt(1+xi*(.2+.3*r))
            self.assertAlmostEqual(ray.speed(r,xi)/expected,1,places=13)
            root=ray.crossing(500.,xi)
            direct=brentq(lambda x:100*np.exp(3*x)/np.sqrt(1+xi*(.2+.3*x))-500,.1,1)
            self.assertAlmostEqual(root,direct,places=10)
        self.assertLess(ray.crossing(500.,-.85),ray.crossing(500.,.75))

    def test_failure_gap_cannot_be_crossed(self):
        valid=np.ones(10,dtype=bool);valid[4:6]=False
        ray=self.cache.Ray(self.ray(valid))
        self.assertTrue(np.isnan(ray.speed(.55,0)))
        self.assertTrue(np.isnan(ray.crossing(100*np.exp(3*.55),0)))

    def test_known_composition_singularity_is_not_interpolated(self):
        rho=np.array([.1,.4,.7,.9,.9999])
        data=dict(theta=0.,rho=rho,a=rho,valid=np.ones(5,dtype=bool),
            log_speed_factor=np.log(100)-.5*np.log1p(-rho),
            log_transport_factor=np.full(5,np.log(100.)))
        ray=self.cache.Ray(data)
        self.assertAlmostEqual(ray.speed(.98,.7)/(100/np.sqrt((1-.98)*(1+.7*.98))),1,places=12)

    def test_no_extrapolation_or_invalid_denominator(self):
        ray=self.cache.Ray(self.ray())
        self.assertTrue(np.isnan(ray.speed(.05,0)))
        self.assertTrue(np.isnan(ray.crossing(1.,0)))
        with self.assertRaises(ValueError):ray.speed(.8,-5)

    def test_xi_is_not_part_of_thermodynamic_identity(self):
        base={'T_0plus_MeV':0.,'xi':-.85,'ms_MeV':0.,'B14_MeV':189.}
        self.assertEqual(self.cache.physical_identity(base),self.cache.physical_identity(dict(base,xi=.7)))
        self.assertNotEqual(self.cache.physical_identity(base),self.cache.physical_identity(dict(base,T_0plus_MeV=.1)))

    def test_loading_rejects_changed_sources_and_warm_cache(self):
        base={'T_0plus_MeV':0.,'ms_MeV':0.}
        payload={'format':'adiabatic_xi_cache_v1','physics':base,'source_hashes':{'solver':'abc'},'rays':[self.ray()]}
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'cache.npy';np.save(path,payload,allow_pickle=True)
            self.cache.load(path,source_hashes={'solver':'abc'},physics=dict(base,xi=.7))
            with self.assertRaises(ValueError):self.cache.load(path,source_hashes={'solver':'changed'},physics=base)
            with self.assertRaises(ValueError):self.cache.load(path,source_hashes={'solver':'abc'},physics=dict(base,T_0plus_MeV=.1))

    def test_fit_recovers_known_parameter(self):
        rows=[self.ray(),dict(self.ray(),theta=.5)]
        model=self.cache.Model({'rays':rows})
        target=np.array([r.crossing(500,.3) for r in model.rays])
        fitted=model.fit(500.,target,bounds=(-.9,.9))
        self.assertAlmostEqual(fitted['xi'],.3,places=5)
        self.assertLess(fitted['rms'],1e-8)

    def test_fast_module_does_not_import_solver(self):
        import subprocess
        result=subprocess.run([sys.executable,'-B','-c',
            f'import sys; sys.path.insert(0,{str(DIRECTORY)!r}); import xi_cache; '
            'assert not any(x.startswith("RMFsolver") for x in sys.modules)'],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)

if __name__=='__main__':
    unittest.main()
