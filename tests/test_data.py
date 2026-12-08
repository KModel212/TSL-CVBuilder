"""Split loader on the committed data/tsl_one_s_dataset.json metadata."""

from tsl import data


def test_classes_follow_shared_manifest_order():
    cls = data.classes()
    assert len(cls) == 184 and len(set(cls)) == 184
    if data.MANIFEST_JSON.exists():
        expected = data.load_manifest(data.MANIFEST_JSON)["classes"]
    else:
        expected = [entry["gloss"] for entry in data.read_json(data.DATASET_JSON)]
    assert cls == tuple(expected)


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


def test_committed_manifest_is_the_shared_one():
    manifest = data.load_manifest(data.MANIFEST_JSON)
    assert manifest["manifest_sha256"] == (
        "5feed9c1c75075738d93dbbceeb456586a61a4f87c42554598555462f5b39047"
    )
    assert manifest["metadata_sha256"] == data.file_sha256(data.DATASET_JSON)
    assert manifest["audit"]["split_counts"] == {"train": 3327, "val": 468, "test": 357}
