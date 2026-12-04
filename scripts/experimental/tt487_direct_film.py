"""Compare the two autonomous joint controllers on the verified held example."""
from . import tt482_comparison_film as film, tt487_teacher_residual as study
from .tt4_transfer_trial import _hash, _read


def main():
    proof=study.ROOT/"native-best.json"
    registered=_read(proof)
    ident=registered["id"]
    shot=study.seal()["shots"][str(ident)]
    records=[]
    for role,label in (("raw","base"),("residual","trained")):
        src=study.ROOT/f"held-{ident}-{role}.json.gz"
        if _hash(src)!=registered["roles"][role]["tape_sha256"]:raise ValueError("Different verified point")
        g=_read(src)
        records.append(dict(id=ident,role=label,value=g["summary"]["legal"],
                       points=[dict(shot=shot,card=g["card"],game=dict(g,actions=g["commands"]))]))
    film.render_pairs(records,[ident],study.ROOT/"seventeen-returns.mp4",
                      ("Base controller","Learned correction"),study.ROOT/"film.json",_hash(proof))


if __name__=="__main__":main()
