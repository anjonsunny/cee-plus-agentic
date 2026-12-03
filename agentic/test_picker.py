"""The picture beside the NEW TRY form: every thing that can be picked,
boxed; a click picks it (Sunny, 2026-11-23). Hermetic."""
from PIL import Image

from agentic import ui, ui_intervene as ui_iv
from agentic.test_ui_intervene import _by_class, _flat
from agentic.test_ui_views import _find


def _info(tmp_path, same=None):
    img = tmp_path / "s.png"
    Image.new("RGB", (400, 200), (40, 90, 200)).save(img)
    objs = [("house_1", [0, 0, 200, 150]), ("person_1", [80, 90, 100, 120]),
            ("car_1", [220, 100, 320, 160]), ("fire_1", [10, 10, 60, 60]),
            ("tree_1", [350, 0, 399, 150])]
    result = {"image_size": [400, 200], "same_hazards": same or [],
              "detected_objects": [{"object_id": o, "label": o.rsplit("_", 1)[0], "bbox": b}
                                   for o, b in objs]}
    cands = [{"object_id": "house_1", "state": "burning"},
             {"object_id": "fire_1", "state": "spreading"},
             {"object_id": "car_1", "state": "burning"},
             {"object_id": "person_1", "state": "standing", "variable_role": "victim"},
             {"object_id": "ghost_9", "state": "x"}, None]
    return {"image": str(img), "result": result, "candidates": cands, "picked_by": {}}


def test_every_thing_that_can_be_picked_is_boxed_and_the_pick_is_thick(tmp_path):
    info = _info(tmp_path)
    (wrap,) = ui_iv.picker_component(info, "car_1", lambda oid: {"type": "iv-pick", "oid": oid})
    assert wrap.children[0].src.startswith("data:image/jpeg;base64,")
    boxes = _by_class(wrap, "iv-pick-box")
    by = {getattr(b, "data-pick"): b for b in boxes}
    assert set(by) == {"house_1", "fire_1", "car_1", "person_1"}     # not the tree, not a ghost
    assert "picked" in by["car_1"].className and "picked" not in by["house_1"].className
    # every box yellow; the pick is turned green by its class
    assert by["house_1"].style["borderColor"] == by["person_1"].style["borderColor"] == "#facc15"
    assert by["house_1"].title == "pick house_1 (hazard)"
    assert by["person_1"].title == "pick person_1 (victim)"
    # the pick is green ON THE BOX ITSELF, so it shows without a page reload
    assert by["car_1"].style["borderColor"] == "#22c55e"
    assert by["car_1"].style["borderWidth"] == "4px"
    assert by["car_1"].children.style["background"] == "#22c55e"
    assert by["house_1"].children.style["background"] == "#facc15"
    assert {k: by["car_1"].style[k] for k in ("left", "top", "width", "height")} == {
        "left": "55.00%", "top": "50.00%", "width": "25.00%", "height": "30.00%"}
    assert by["car_1"].id == {"type": "iv-pick", "oid": "car_1"}
    # a small box inside a big one is drawn after it, so it can be clicked
    order = [getattr(b, "data-pick") for b in boxes]
    assert order.index("person_1") > order.index("house_1")
    # the picture is made once
    assert ui_iv.small_image(info["image"]) is ui_iv.small_image(info["image"])


def test_a_same_hazard_pair_is_picked_and_drawn_together(tmp_path):
    info = _info(tmp_path, same=[["fire_1", "house_1"]])
    assert ui_iv.pick_unit(info, "fire_1") == ["fire_1", "house_1"]
    (wrap,) = ui_iv.picker_component(info, "fire_1")
    thick = {getattr(b, "data-pick") for b in _by_class(wrap, "iv-pick-box")
             if "picked" in b.className}
    assert thick == {"fire_1", "house_1"}
    # a click on either member picks the pair's one option
    opts = ui_iv.target_options(info)
    values = [o["value"] for o in opts]
    assert ("house_1" in values) != ("fire_1" in values)             # one option for the two
    pair = "house_1" if "house_1" in values else "fire_1"
    assert ui_iv.option_for(info, opts, "fire_1") == pair
    assert ui_iv.option_for(info, opts, "house_1") == pair
    assert ui_iv.option_for(info, opts, "car_1") == "car_1"
    assert ui_iv.option_for(info, opts, "tree_1") == ""              # cannot be picked


def test_no_picture_no_size_or_nonsense_shows_nothing(tmp_path):
    info = _info(tmp_path)
    assert ui_iv.picker_component(None, "car_1") == []
    assert ui_iv.picker_component({**info, "image": ""}, "car_1") == []
    assert ui_iv.picker_component({**info, "image": str(tmp_path / "nope.png")}, "car_1") == []
    for bad in (None, "x", [0, 5], [400]):
        assert ui_iv.picker_component(
            {**info, "result": {**info["result"], "image_size": bad}}, "car_1") == []
    odd = {**info, "result": {**info["result"], "detected_objects": [
        None, {"object_id": "car_1", "bbox": "zz"}, {"object_id": "house_1", "bbox": [5, 5, 1, 1]},
        {"object_id": "fire_1", "bbox": [1, 2, 3, True]}]}}
    (wrap,) = ui_iv.picker_component(odd, None)
    assert _by_class(wrap, "iv-pick-box") == []                       # the picture, no boxes
    assert ui_iv.pick_unit(None, None) == [] and ui_iv.option_for(None, None, None) == ""
    assert ui_iv.small_image(None) is None


def test_the_three_rows_are_on_one_side_and_the_picture_across_them():
    top, _ = _find(ui.app.layout, "iv-picker")
    rows, anc = _find(ui.app.layout, "iv-target")
    form_top = [a for a in anc if getattr(a, "className", "") == "iv-form-top"]
    assert form_top, "WHAT sits inside the two-column row"
    left, right = form_top[0].children
    # the right column: the original with its boxes, and under it the uploaded edit
    assert left.className == "iv-form-rows"
    assert [k.id for k in right.children] == ["iv-picker", "iv-edited-preview"]
    for wid in ("iv-target", "iv-kind", "iv-modality"):
        assert _find(left, wid) is not None                           # all three rows on the left
    assert _find(left, "iv-picker") is None
    # a click picks; the dropdown follows
    from unittest.mock import patch
    opts = [{"label": " car_1", "value": "car_1"}, {"label": " house_1", "value": "house_1"}]
    Trig = type("T", (), {"triggered_id": {"type": "iv-pick", "oid": "house_1"}})()
    with patch.object(ui, "ctx", Trig), patch.object(ui, "_iv_info", lambda r: None):
        assert ui.iv_pick([0, 1], opts, "base") == "house_1"
        assert ui.iv_pick([0, 0], opts, "base") is ui.dash.no_update    # nothing clicked
    Trig2 = type("T", (), {"triggered_id": {"type": "iv-pick", "oid": "tree_1"}})()
    with patch.object(ui, "ctx", Trig2), patch.object(ui, "_iv_info", lambda r: None):
        assert ui.iv_pick([1], opts, "base") is ui.dash.no_update       # not an option
    with patch.object(ui, "_iv_info", lambda r: None):
        assert ui.iv_picker("car_1", opts, "nope") == []


def test_the_pick_has_its_own_colour_and_the_upload_sits_under_the_caption():
    """Sunny, 2026-11-23: "thicker bbox not working. Make the color of the
    picked one different", and "make the upload edited image button below
    caption... so the picker picture can be bigger"."""
    page = ui.app.index_string
    assert ".iv-pick-box.picked { border-width:4px; border-color:#22c55e !important;" in page
    assert ".iv-pick-box.picked span { background:#22c55e !important;" in page
    assert (ui_iv.PICK_OTHER, ui_iv.PICK_PICKED) == ("#facc15", "#22c55e")
    left = [a for a in _find(ui.app.layout, "iv-target")[1]
            if getattr(a, "className", "") == "iv-form-rows"][0]
    ids = [getattr(k, "id", None) for k in left.children]
    assert ids.index("iv-caption-wrap") + 1 == ids.index("iv-upload-wrap")   # stacked, upload below
    assert _find(left, "iv-instructions") is not None
    _picker, anc = _find(ui.app.layout, "iv-picker")
    assert anc[-1].style["flex"] == "0 0 46%"                               # a large picture
    # the channel switch still hides the box that is not needed
    cap, img = ui.iv_show_channel("caption")
    assert cap["display"] == "block" and img["display"] == "none"
    cap, img = ui.iv_show_channel("image")
    assert cap["display"] == "none" and img["display"] == "block"


def _upload(size=(400, 200), colour=(200, 60, 40)):
    import base64
    import io
    buf = io.BytesIO()
    Image.new("RGB", size, colour).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def test_the_uploaded_edit_is_shown_under_the_original_with_the_same_boxes(tmp_path):
    """Sunny, 2026-12-02: "show the edited image with bbox just below the
    original image with bbox... currently we show only a thumbnail in the
    button"; "we can also see the change". The edit has not been looked at
    yet, so the ORIGINAL's boxes are drawn on it, at the same places: an
    object that was removed or moved leaves its box empty."""
    info = _info(tmp_path)
    (orig,) = ui_iv.picker_component(info, "car_1")
    (block,) = ui_iv.edited_preview(info, "car_1", _upload())
    assert _flat(_by_class(block, "iv-edit-title")[0]) == (
        "your edit \u00b7 the original's boxes, at the same places")
    (wrap,) = _by_class(block, "iv-pick-wrap")
    # the uploaded picture, not the original
    assert wrap.children[0].src.startswith("data:image/jpeg;base64,")
    assert wrap.children[0].src != orig.children[0].src
    # the same boxes at the same places, the pick in green
    place = lambda w: [(getattr(b, "data-pick"), b.style["left"], b.style["top"],   # noqa: E731
                        b.style["width"], b.style["height"]) for b in _by_class(w, "iv-pick-box")]
    assert place(wrap) == place(orig)
    picked = [b for b in _by_class(wrap, "iv-pick-box") if "picked" in b.className]
    assert [getattr(b, "data-pick") for b in picked] == ["car_1"]
    assert picked[0].style["borderColor"] == ui_iv.PICK_PICKED
    # shown, not clickable: no id, no click counter, and it says what it is
    for b in _by_class(wrap, "iv-pick-box"):
        assert "static" in b.className and getattr(b, "id", None) is None
        assert getattr(b, "n_clicks", None) is None and "in the original" in b.title
    # the original's boxes are still clickable
    assert all(getattr(b, "n_clicks", None) == 0 for b in _by_class(orig, "iv-pick-box"))
    # a picture of another shape: the boxes may be off, and it says so
    assert not _by_class(block, "iv-edit-shape")
    (tall,) = ui_iv.edited_preview(info, "car_1", _upload((200, 400)))
    assert "another shape" in _flat(_by_class(tall, "iv-edit-shape")[0])
    # a bigger copy of the same shape is fine, and is sent back small
    (big,) = ui_iv.edited_preview(info, "car_1", _upload((1600, 800)))
    assert not _by_class(big, "iv-edit-shape")
    assert len(_by_class(big, "iv-pick-wrap")[0].children[0].src) < 40000


def test_the_edit_preview_reads_malformed_uploads_without_raising(tmp_path):
    info = _info(tmp_path)
    for bad in (None, "", "x", 3, [], "data:image/png;base64,", "data:image/png;base64,AAAA",
                "data:text/plain;base64,aGVsbG8="):
        assert ui_iv.edited_preview(info, "car_1", bad) == []
        assert ui_iv.small_upload(bad) == (None, None)
    # no run on screen, or one whose boxes cannot be read
    assert ui_iv.edited_preview(None, "car_1", _upload()) == []
    assert ui_iv.edited_preview({"result": {}}, "car_1", _upload()) == []
    # the page callback: nothing before an upload, and never an error without a run
    assert ui.iv_edited_preview(None, "car_1", [], "nope") == []
    assert ui.iv_edited_preview(_upload(), "car_1", [], "nope") == []
