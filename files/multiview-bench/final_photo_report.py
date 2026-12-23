"""Final 12, enrolment-photo calibration for every model; headline = both filtered (FINAL_PROTOCOL.md, 20 Dec)."""
import runpy, io, contextlib
with contextlib.redirect_stdout(io.StringIO()): n=runpy.run_path('nogrid_report.py')
L,cmp=n['L'],n['cmp']; R,N=L('scores_finalphoto.json'),L('scores_finalphoto_nogrid.json'); R6=L('scores_tiltfinal_6.json'); o,g,s='ours_realft3','gagavatar','semface'
cmp('HEADLINE ours vs gagavatar, both filtered',N,o,N,g); cmp('ours filtered vs gagavatar raw',N,o,R,g); cmp('raw vs raw',R,o,R,g)
cmp('ours vs semface, both filtered',N,o,N,s); cmp('gagavatar photo vs constant +6, raw',R,g,R6,g)
lam={k:r for k,r in L('scores_lam_512.json').items()}; cmp('LAM raw vs ours filtered',lam,'lam',N,o)
