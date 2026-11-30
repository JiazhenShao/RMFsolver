"""Verify response-audit claims/artifacts; production files are only read."""
import ast
import hashlib
import json
import re
from pathlib import Path
from PIL import Image

EVIDENCE=Path(__file__).resolve().parent
AUDIT=EVIDENCE.parent
ROOT=AUDIT.parents[2]
report=AUDIT/'REPORT.md'
texts=[report]+sorted(EVIDENCE.glob('response-*/findings.md'))
missing=[]
for document in texts:
    text=document.read_text()
    for target in re.findall(r'!?\[[^\]]*\]\((<[^>]+>|[^\s)]+)\)',text):
        target=target.strip('<>')
        if target.startswith(('http://','https://','#')): continue
        target=re.sub(r':\d+$','',target.split('#')[0])
        path=Path(target) if target.startswith('/') else document.parent/target
        # The manifest itself is created only after the checks below pass.
        if path.resolve()==EVIDENCE/'response-verification.json': continue
        if not path.exists():missing.append({'document':str(document.relative_to(ROOT)),'target':target})
assert not missing, missing
assert not re.search(r'Main\.tex:\d+',report.read_text())
assert '<!-- COLD_EVIDENCE -->' not in report.read_text()
for script in EVIDENCE.glob('response-*/*.py'):ast.parse(script.read_text())

residual=json.loads((EVIDENCE/'response-residual/summary.json').read_text())
assert len(residual)==8
assert sum(row['samples'] for row in residual)==63561
assert all(row['saved_speed_relative_difference']==0 for row in residual)
max_core=max(max(row['residuals']['core'][name] for name in ('density_local','reaction_local')) for row in residual)
max_global=max(max(row['residuals']['all'][name] for name in ('density_global','reaction_global')) for row in residual)
assert max_core<5e-4 and max_global<5e-4
max_pressure=max(row['conservation']['pressure'] for row in residual)
assert max_pressure<1e-8
cold=json.loads((EVIDENCE/'response-cold/cold-uniqueness.json').read_text())
assert len(cold['cases'])==2
for case in cold['cases']:
    assert case['mismatch_strictly_decreasing']
    assert len(case['scan'])==51
    assert abs(case['phase_plane_relative_to_bvp'])<4e-8
    assert all(row['success'] for row in case['seeds']+case['temperatures'])
dependencies=json.loads((EVIDENCE/'response-recipe/dependency-trace.json').read_text())
assert sum(panel['accepted_numerical_records_poisoned'] for panel in dependencies.values())==3596
for panel in dependencies.values():
    assert all(panel[key] for key in ('numerical_speed_array_identical','effective_xi_array_identical','contour_offset_array_identical'))

figures=[]
for folder in ('response-cold','response-residual'):
    for path in sorted((EVIDENCE/folder).glob('*.png')):
        with Image.open(path) as im:
            dimensions=im.size;im.verify()
        pdf=path.with_suffix('.pdf')
        assert pdf.exists() and pdf.read_bytes().startswith(b'%PDF-')
        figures.append({'png':str(path.relative_to(EVIDENCE)),'pdf':str(pdf.relative_to(EVIDENCE)),'dimensions':dimensions})
assert len(figures)==11
baseline=Path('/private/tmp/nsm-audit-2026-11-03/root/response-protected-before.json')
protected=json.loads(baseline.read_text())
changed=[]
for name,old in protected.items():
    path=ROOT/name
    if not path.exists():changed.append(name);continue
    stat=path.stat()
    if {'size':stat.st_size,'mtime_ns':stat.st_mtime_ns}!=old:changed.append(name)
concurrent_manuscript_names={
    'Main.tex','Main.pdf','Main.aux','Main.log','Main.blg','Main.bbl',
    'Main.out','Main.fdb_latexmk','Main.synctex.gz','Main.fls','MainNotes.bib',
}
unexpected=[name for name in changed if not (
    Path(name).parent==Path('Latex_writting') and Path(name).name in concurrent_manuscript_names)]
assert not unexpected,unexpected
pdf_before=Path('/private/tmp/nsm-audit-2026-11-03/root/manuscript-layout.txt').read_text().split('\f')
pdf_after=Path('/private/tmp/nsm-audit-2026-11-03/root/manuscript-response-final.txt').read_text().split('\f')
assert len(pdf_before)==len(pdf_after)
changed_pdf_text_pages=[i+1 for i,(old,new) in enumerate(zip(pdf_before,pdf_after)) if old!=new]
assert changed_pdf_text_pages==[14,15]
sha=hashlib.sha256((ROOT/'RMFsolver/phase_velocity.py').read_bytes()).hexdigest()
assert sha=='6595d333af5734ecc87e77ebd54557d1494d5cc53e1a2050c6de4396daf767f5'
output=dict(date='2026-11-03',protected_files_checked=len(protected),
            protected_existing_files_changed=changed,
            concurrent_manuscript_changes='Observed during audit; author xi comments added and manuscript rebuilt. Audit tools did not write manuscript files. Refreshed PDF checked; section/equation/page references unchanged.',
            concurrent_pdf_text_pages_changed=changed_pdf_text_pages,
            unexpected_protected_changes=unexpected,
            protection_check='size and nanosecond modification time versus pre-response snapshot; solver SHA256 additionally checked',
            missing_report_links=missing,source_sha256=sha,
            reviewed_manuscript_pdf_sha256=hashlib.sha256((ROOT/'Latex_writting/Main.pdf').read_bytes()).hexdigest(),
            reviewed_manuscript_source_sha256=hashlib.sha256((ROOT/'Latex_writting/Main.tex').read_bytes()).hexdigest(),
            manuscript_reference_style='PDF section/equation/figure; no Main.tex line references in updated report',
            report_sha256=hashlib.sha256(report.read_bytes()).hexdigest(),
            new_checks=dict(profiles=8,off_node_samples=63561,maximum_core_local_residual=max_core,
                            maximum_global_residual=max_global,maximum_pressure_conservation_error=max_pressure,
                            cold_scalar_cases=2,cold_seed_checks=8,cold_positive_temperature_probes=8,
                            numerical_records_in_dependency_check=3596),
            parent_reverification=['cold phase-plane script rerun','residual derivatives/direct formulas recomputed from captured curves','diagnostic dependency script rerun'],
            figures=figures)
(EVIDENCE/'response-verification.json').write_text(json.dumps(output,indent=2)+'\n')
print(json.dumps({key:value for key,value in output.items() if key!='figures'},indent=2))
