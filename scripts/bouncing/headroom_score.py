"""Desk 24. How much unexecuted lift should the controller request? Offline."""
from scripts.continual.bounce_headroom import restrict, unload
from scripts.continual.bounce_follow import rising
from .label_score import run_cli
from .headroom_audit import archive


class Comparison:
    def __init__(self,study):
        self.previous = {}
        self.study = study
        self.roles = dict(prior="pan",relative="pan")
        if study=="feedback":
            self.roles = dict(relative="pan")
        elif study=="pilot":
            self.roles.update(one="pan",two="pan",three="pan",opposite="pan")
        elif study=="slack":
            self.roles.update(one="pan",small="pan",medium="pan",reverse="pan",responsive="pan")
        elif study=="rise":
            self.roles.update(home="pan",pending="pan",learned="pan",partial="pan",
                              short="pan",long="pan")
        elif study=="early":
            self.roles.update(brief="pan",packet="pan",early_partial="pan",protect="pan")
        elif study=="check":
            self.roles.update(frozen="pan_frozen",cold="pan_cold",fresh="pan",partial="pan",
                              learned="pan",reset="reset",hold="hold",short="pan")
        elif study=="render":
            self.roles.update(frozen="pan_frozen",partial="pan",learned="pan")
        elif study!="pair":
            raise ValueError("Unknown comparison")

    def configure(self,t,k):
        if t.lift_range is None:
            return
        if t.follow is None:
            t.follow = t.drop.player.update.__self__
        t.use_window(self.previous.get(k))
        if k=="prior" or self.study=="feedback":
            return
        mode = k
        if k=="relative":
            mode = "breakaway" if self.study=="slack" else "carry"
        choose = t.choose
        count = 0
        def bounded(q,ref):
            nonlocal count
            action = choose(q,ref)
            if t.active is None:
                return action
            if self.study=="early":
                if k=="packet":
                    seen = t.follow.seen
                else:
                    seen = count or rising(t.samples)
                if not seen or count>=(1 if k=="brief" else 2):
                    return action
                count += 1
                if t.session.last-t.active>.19 or (k=="protect" and t.follow.seen):
                    return action
                return unload(t.window,ref,action,t.stride,"partial" if k=="early_partial" else "pending")
            if self.study not in ("pilot","slack"):
                if not t.follow.seen or count>=dict(short=1,long=4).get(k,2):
                    return action
                count += 1
                rule = "balance" if self.study=="rise" or k=="short" else "pending"
                if k in ("home","pending","learned","partial"):
                    rule = k
                return unload(t.window,ref,action,t.stride,rule)
            return restrict(t.window,ref,action,t.stride,mode)
        t.choose = bounded

    def outcome(self,t,k,r):
        if self.study=="feedback":
            r["motion"] = archive(dict(active=t.active,exchanges=t.session.log,
                                       terminal_feedback=t.last_feedback))
        if t.window is not None and t.window.samples and k!="fresh":
            self.previous[k] = t.window.export()


if __name__=="__main__":
    run_cli(__doc__,("pilot","slack","rise","check","pair","render","early","feedback"),Comparison)
