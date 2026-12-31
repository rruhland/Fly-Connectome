"""CL2098. Prospective offline TT2260 games. Nothing is allocated on import."""
from contextlib import contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
from unittest.mock import patch

from . import new_matches98 as feed, new_matches98_referee as referee
from . import new_matches98_native as native


def write_once(path, item):
    with path.open("x") as f:
        json.dump(item, f, allow_nan=False, sort_keys=True, indent=2)
        f.write("\n")


@contextmanager
def streams(deck, match, oracle):
    """Scoped to a single offline worker. Reject accidental use on legacy decks."""
    source = feed.source(deck["recipe"])
    if deck != referee.schedule(source):
        raise ValueError("Changed registered stream")
    expected = feed.digest(deck)
    checked = None

    def live(plan, i, j):
        if plan is not deck:
            raise ValueError("The active game is on a different roster")
        return source.serve(i,j)

    def witness(plan, i, j):
        nonlocal checked
        if plan is not checked and feed.digest(plan) != expected:
            raise ValueError("The witness read a different roster")
        checked = plan
        c,q = feed.serve(plan["recipe"], i, j)
        if not j and (c!=plan["assessment"][i] or feed.fingerprint(q)!=plan["fingerprints"][str(c["id"])]):
            raise ValueError("Mismatched opening")
        return c,q

    with patch.object(match,"serve",live),patch.object(oracle,"required_serve",witness):
        yield source


@dataclass(frozen=True)
class Study:
    """A future CL's predeclared question, donor module, total starts and driver."""
    root: Path
    donor: object
    starts: int
    driver: Path

    @property
    def source(self):
        tag = self.root.name.split("_",1)[0]
        if not tag.startswith("cl") or not tag[2:].isdigit() or int(tag[2:])<=2098:
            raise ValueError("Supply a new numbered study directory")
        if tag!=f"cl{int(tag[2:])}":
            raise ValueError("Noncanonical study path")
        return feed.Source(int(tag[2:]), self.starts)

    @property
    def declaration(self):
        return self.root/"new-matches-lock.json"

    @property
    def manifest(self):
        return self.root/"new-matches.json"

    def intent(self, locked):
        roles = list(self.donor.ROLES)
        if len(set(roles))!=len(roles) or not {"carry","frozen"} <= set(roles):
            raise ValueError("Matched updating and frozen roles required")
        files = [self.driver,self.root/"PROTOCOL.md",Path(__file__),
                 *(Path(m.__file__) for m in (self.donor,feed,referee,native))]
        return dict(recipe=self.source.recipe(), roles=roles, pins=native.pins(files),
                    donor=dict(locked))

    def seal(self):
        """One-way commitment to all arms, code and stream before exposing cards."""
        with self.donor.court("carry") as (_,_,_,locked):
            intent = self.intent(locked)
        pattern = f"cl{self.source.study}_*/{self.declaration.name}"
        if (len(list(self.root.parent.glob(f"cl{self.source.study}_*"))) != 1 or
                any(self.root.parent.glob(pattern)) or self.manifest.exists()):
            raise FileExistsError("Study number already spent")
        write_once(self.declaration, intent)
        write_once(self.manifest, dict(lock=feed.digest(intent),deck=referee.schedule(self.source)))

    def checked(self, locked):
        intent = self.intent(locked)
        if json.loads(self.declaration.read_bytes()) != intent:
            raise ValueError("The source, player, protocol or comparison changed")
        manifest = json.loads(self.manifest.read_bytes())
        if manifest != dict(lock=feed.digest(intent),deck=referee.schedule(self.source)):
            raise ValueError("Changed roster")
        return manifest["deck"]

    @contextmanager
    def court(self, role):
        from scripts.experimental import tt462_streak_match as match, tt462_streak_witness as oracle
        if role not in self.donor.ROLES:
            raise ValueError(role)
        job = self.donor.job
        with self.donor.court(role) as (_,practice,models,locked):
            deck = self.checked(locked)
            refs = {**locked, **native.pins([self.declaration,self.manifest])}
            with (streams(deck,match,oracle),
                  patch.multiple(job,ROOT=self.root,DECK=self.manifest,PLAN=self.root/"PROTOCOL.md")):
                yield deck,practice,models,refs

    def play(self):
        """Same public learner and exact reuse as CL2077. No filtering or truncation."""
        job = self.donor.job
        ready = native.READY
        with (self.court("carry") as (deck,practice,models,locked),
              self.donor.pressure.clearance.fast.enabled(),job.field.court(ready) as (env,capture),
              job.guard.supported() as absent,self.donor.speed.enabled(env,capture) as (camera,measures)):
            players = {role:job.player(role,practice) for role in self.donor.ROLES}
            seen = {role:set() for role in players}
            for i in range(self.starts):
                for role,player in players.items():
                    path = job.path(role,i)
                    n = len(absent)
                    if path.exists():
                        row = job.read(path)
                        self.metadata(row,i,role,locked)
                        referee.audit(self.source,i,row["game"],seen[role])
                        job.reissue(player,models,row)
                        if row["absent"] != absent[n:]:
                            raise ValueError("Coverage changed on resume")
                        continue
                    start = job.cpu()
                    before = job.state(player)
                    prior = measures.copy()
                    game = job.game.launch(env,deck,i,ready,player,models,camera,job.controller(role))
                    after = job.state(player)
                    referee.audit(self.source,i,game,seen[role])
                    if role=="frozen" and before!=after:
                        raise ValueError("Frozen player wrote memory")
                    job.game.write(path,dict(i=i,role=role,deck=str(self.manifest),ready=ready,
                        before=before,after=after,pins=locked,game=game,absent=absent[n:],
                        cpu=job.cpu()-start,cache=dict(measures-prior)))

    def metadata(self, row, i, role, locked):
        if (row["i"],row["role"],row["deck"],row["pins"],row["ready"]) != (
                i,role,str(self.manifest),locked,native.READY):
            raise ValueError("Mismatched saved game")
        if role=="frozen" and row["before"]!=row["after"]:
            raise ValueError("Frozen history changed")

    def verify(self, role):
        """Action and memory reissue, native proof with pressure monitor, all N games."""
        from . import intercept_games as current, rival_clearance_score as clearance
        from . import rival_stride63_score as contrast, rally_reuse_score as motion
        donor = self.donor
        job = donor.job
        files = {self.declaration,self.manifest,Path(__file__),Path(clearance.__file__),
                 Path(contrast.__file__),Path(motion.__file__),Path(donor.pressure.__file__)}
        with self.court(role) as (_,practice,models,locked):
            paths = [job.path(role,i) for i in range(self.starts)]
            games, unsupported = [], 0
            with current.context(),job.guard.supported() as absent:
                player = job.player(role,practice)
                for i,path in enumerate(paths):
                    row = job.read(path)
                    self.metadata(row,i,role,locked)
                    n = len(absent)
                    job.reissue(player,models,row)
                    if row["absent"]!=absent[n:]:
                        raise ValueError("Coverage changed on audit")
                    games.append(row["game"])
                unsupported = len(absent)
            result = referee.history(self.source,games)
            changes = contrast.change(games)
            speeds = motion.motion(games)
            report = self.root/f"{role}.json"
            with donor.pressure.monitor(files) as shadow:
                donor.proof.witness.verify(paths,self.manifest,report)
            proof = json.loads(report.read_bytes())
            if native.pins(proof["pins"]) != proof["pins"]:
                raise ValueError("Native proof sources differ")
            offset, checks = 0, []
            for i,(row,game) in enumerate(zip(proof["rows"],games,strict=True)):
                if row["i"]!=i or row["score"]!=game["returns"]:
                    raise ValueError("Native score changed")
                n = len(game["points"])
                series = shadow[offset:offset+n]
                if [q["scored"] for q in series]!=[q["closing_count"] for q in game["points"]]:
                    raise ValueError("Clearance witness missed a point")
                checks.append(dict(i=i, points=series))
                offset += n
            if offset!=len(shadow):
                raise ValueError("Extra replay points")
        physical = clearance.summary(checks)
        files.add(report)
        write_once(self.root/f"clearance-{role}.json",dict(rows=checks,pins=native.pins(files)))
        return dict(**result,unsupported=unsupported,changes=changes,motion=speeds,clearance=physical)
