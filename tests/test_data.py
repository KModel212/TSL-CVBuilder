"""Split loader on the committed tsl_one_s_dataset.json (labels only, no signer data)."""

from tsl import data


def test_classes_sorted_by_gloss_id():
    cls = data.classes()
    assert len(cls) == 184 and len(set(cls)) == 184
    first = {}
    for c in data.load_split("train") + data.load_split("val") + data.load_split("test"):
        first.setdefault(c.label, data.gloss_id(c.video_id))
    ids = [first[i] for i in range(184)]
    assert ids == sorted(ids)


def test_official_counts_and_order():
    sizes = {s: len(data.load_split(s)) for s in data.SPLITS}
    assert sizes == {"train": 3327, "val": 468, "test": 357}
    for s in data.SPLITS:
        ids = [c.video_id for c in data.load_split(s)]
        assert ids == sorted(ids)


def test_clip_fields():
    c = data.load_split("val")[0]
    assert c.signer == c.video_id[:2]
    assert data.classes()[c.label] == c.gloss


def test_available_filters(capsys):
    val = data.load_split("val")
    keep = {c.video_id for c in val[2:]}
    got = data.load_split("val", available=keep)
    assert [c.video_id for c in got] == [c.video_id for c in val[2:]]
    assert val[0].video_id in capsys.readouterr().out


def test_signers_overlap_but_not_within_a_gloss():
    by_gloss = {}
    for s in data.SPLITS:
        for c in data.load_split(s):
            by_gloss.setdefault(c.label, {}).setdefault(s, set()).add(c.signer)
    for splits in by_gloss.values():
        train = splits.get("train", set())
        assert not train & splits.get("val", set())
        assert not train & splits.get("test", set())
