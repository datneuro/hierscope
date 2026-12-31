import numpy as np
import pytest
import tifffile

from hierscope.io import _czi_metadata, _to_czyx, load_image, read_image
from hierscope.simulate import synthetic_stack


def test_imagej_tiff_voxel_and_labels(tmp_path):
    arr, _ = synthetic_stack(rng=1)  # (C, Z, Y, X)
    zcyx = np.ascontiguousarray(np.transpose(arr, (1, 0, 2, 3)))
    tifffile.imwrite(tmp_path / "fiji.tif", zcyx, imagej=True, resolution=(1 / 0.4, 1 / 0.4),
                     metadata={"axes": "ZCYX", "spacing": 1.0, "unit": "um", "Labels": ["nuc", "m1", "m2"] * zcyx.shape[0]})
    back, meta = read_image(tmp_path / "fiji.tif")
    assert meta["format"] == "imagej-tiff"
    np.testing.assert_array_equal(back, arr)
    assert meta["voxel_size_um"] == pytest.approx((1.0, 0.4, 0.4))


def test_imagej_tiff_nanometres(tmp_path):
    zyx = np.zeros((3, 8, 8), np.uint16)
    tifffile.imwrite(tmp_path / "nm.tif", zyx, imagej=True, resolution=(1 / 200, 1 / 200),
                     metadata={"axes": "ZYX", "spacing": 500, "unit": "nm"})
    back, meta = read_image(tmp_path / "nm.tif")
    assert back.shape == (1, 3, 8, 8)
    assert meta["voxel_size_um"] == pytest.approx((0.5, 0.2, 0.2))


def test_plain_tiff_needs_profile(tmp_path):
    tifffile.imwrite(tmp_path / "plain.tif", np.zeros((4, 8, 8), np.uint8), photometric="minisblack")
    back, meta = read_image(tmp_path / "plain.tif")
    assert back.shape[1:] == (4, 8, 8) and back.shape[0] == 1
    with pytest.raises(ValueError, match="voxel size unknown"):
        load_image(tmp_path / "plain.tif")


def test_axis_mapping():
    a = np.arange(2 * 3 * 4 * 5).reshape(3, 2, 4, 5)  # Z, C, Y, X
    np.testing.assert_array_equal(_to_czyx(a, "ZCYX"), np.transpose(a, (1, 0, 2, 3)))
    assert _to_czyx(np.zeros((6, 4, 5)), "IYX").shape == (1, 6, 4, 5)
    assert _to_czyx(np.zeros((4, 5, 3)), "YXS").shape == (3, 1, 4, 5)


def test_unsupported_format(tmp_path):
    with pytest.raises(ValueError, match="bfconvert"):
        read_image(tmp_path / "stack.nd2")


CZI_XML = """<ImageDocument><Metadata>
<Scaling><Items>
<Distance Id="X"><Value>1.5E-07</Value></Distance>
<Distance Id="Y"><Value>1.5E-07</Value></Distance>
<Distance Id="Z"><Value>5E-07</Value></Distance>
</Items></Scaling>
<Information><Image><Dimensions><Channels>
<Channel Id="Channel:0" Name="DAPI"/><Channel Id="Channel:1" Name="Iba1"/>
</Channels></Dimensions></Image></Information>
</Metadata></ImageDocument>"""


def test_czi_metadata_parser():
    vox, names = _czi_metadata(CZI_XML)
    assert vox == pytest.approx((0.5, 0.15, 0.15))
    assert names == ["DAPI", "Iba1"]


def test_czi_roundtrip(tmp_path):
    pyczi = pytest.importorskip("pylibCZIrw.czi")
    arr, _ = synthetic_stack(rng=2)
    arr = arr.astype(np.uint16)
    path = str(tmp_path / "stack.czi")
    with pyczi.create_czi(path, exist_ok=True) as w:
        for c in range(arr.shape[0]):
            for z in range(arr.shape[1]):
                w.write(data=arr[c, z][..., np.newaxis], plane={"C": c, "Z": z, "T": 0})
        w.write_metadata(document_name="test", channel_names={0: "nuc", 1: "m1", 2: "m2"},
                         scale_x=0.4e-6, scale_y=0.4e-6, scale_z=1.0e-6)
    back, meta = read_image(path)
    assert meta["format"] == "zeiss-czi"
    np.testing.assert_array_equal(back, arr)
    assert meta["voxel_size_um"] == pytest.approx((1.0, 0.4, 0.4))
    assert meta["channel_names"] == ["nuc", "m1", "m2"]
