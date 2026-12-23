# This file is part of tadpl.
#
# Developed for the LSST Data Management System.
# This product includes software developed by the LSST Project
# (https://www.lsst.org).
# See the COPYRIGHT file at the top-level directory of this distribution
# for details of code ownership.
#
# Use of this source code is governed by a 3-clause BSD-style
# license that can be found in the LICENSE file.

from __future__ import annotations

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import SkyCoord

from tadpl import Box, GeneralFrame, Image, Mask, MaskPlane, MaskSchema, SkyProjection
from tadpl.fields import ChebyshevField
from tadpl.psfs import GaussianPointSpreadFunction, PointSpreadFunction
from tadpl.tests.scene import Defect, PointSource, Scene, SceneFields, Source

BBOX = Box.factory[:64, :64]
PIXEL_FRAME = GeneralFrame(unit=u.pix)


@pytest.fixture
def sky_projection() -> SkyProjection:
    """Create a deterministic projection; (0, 0) maps to RA=30, dec=-10."""
    return SkyProjection.gnomonic(SkyCoord(30.0, -10.0, unit="deg"), 0.2 * u.arcsec, PIXEL_FRAME)


def _make_source(sky_projection: SkyProjection, x: float, y: float, flux: u.Quantity) -> PointSource:
    sky = sky_projection.pixel_to_sky(x=x, y=y)
    return PointSource(ra=sky.ra.to(u.deg), dec=sky.dec.to(u.deg), flux=flux)


class BlankSource(Source):
    """A source (not a point source) that adds a constant over its bounding
    box and sets a mask plane over its whole footprint.
    """

    def __init__(self, bbox: Box, value: float = 1.0) -> None:
        self._bbox = bbox
        self._value = value

    @property
    def mask_planes(self) -> tuple[MaskPlane, ...]:
        return (MaskPlane("BLANKED", "Pixels blanked by a test source."),)

    def bbox(self, sky_projection: SkyProjection, psf: PointSpreadFunction) -> Box:
        return self._bbox

    def render(self, sky_projection: SkyProjection, psf: PointSpreadFunction, mask: Mask) -> Image:
        mask.set("BLANKED")
        return Image(self._value, bbox=self._bbox, unit=u.nJy)


def test_default_psf(sky_projection: SkyProjection) -> None:
    """Default PSF is a Gaussian with odd stamp size covering the scene."""
    scene = Scene(SceneFields(bbox=BBOX), sky_projection)
    assert isinstance(scene.psf, GaussianPointSpreadFunction)
    assert scene.psf.sigma == pytest.approx(4.0 / 2.3548200450309493)
    # ceil(6.0 * 4.0) == 24 would not be a valid stamp size.
    assert scene.psf.kernel_bbox.x.size == 25
    assert scene.psf.kernel_bbox.y.size == 25
    assert scene.psf.bounds == BBOX


def test_psf_parameters(sky_projection: SkyProjection) -> None:
    """psf_fwhm and psf_stamp_factor set the default PSF's sigma and stamp."""
    scene = Scene(SceneFields(bbox=BBOX), sky_projection, psf_fwhm=3.7, psf_stamp_factor=5.0)
    assert scene.psf.sigma == pytest.approx(3.7 / 2.3548200450309493)
    assert scene.psf.kernel_bbox.x.size == 19


def test_explicit_psf(sky_projection: SkyProjection) -> None:
    """An explicit psf is used as-is and overrides the FWHM parameters."""
    psf = GaussianPointSpreadFunction(sigma=1.0, bounds=BBOX, stamp_size=7)
    scene = Scene(SceneFields(bbox=BBOX), sky_projection, psf=psf, psf_fwhm=10.0)
    assert scene.psf is psf


def test_photometric_factor(sky_projection: SkyProjection) -> None:
    """photometric_factor builds a constant photometric scaling field."""
    scene = Scene(
        SceneFields(bbox=BBOX),
        sky_projection,
        photometric_factor=1000.0 * u.nJy / u.electron,
    )
    assert isinstance(scene.photometric_scaling, ChebyshevField)
    assert scene.photometric_scaling.unit == u.nJy / u.electron
    assert scene.photometric_scaling(x=1.0, y=2.0) == pytest.approx(1000.0)


def test_photometric_scaling_precedence(sky_projection: SkyProjection) -> None:
    """photometric_scaling takes precedence over photometric_factor."""
    scaling = ChebyshevField(BBOX, np.array([[2.0, 1.0], [0.0, 0.0]]), unit=u.nJy / u.electron)
    scene = Scene(
        SceneFields(bbox=BBOX),
        sky_projection,
        photometric_scaling=scaling,
        photometric_factor=1000.0 * u.nJy / u.electron,
    )
    assert scene.photometric_scaling is scaling


def test_unitless_photometric_scaling(sky_projection: SkyProjection) -> None:
    """Test that photometric scaling without units is rejected."""
    with pytest.raises(ValueError, match="must have units"):
        Scene(
            SceneFields(bbox=BBOX),
            sky_projection,
            photometric_scaling=ChebyshevField(bounds=BBOX, coefficients=np.array([[1000.0]])),
        )


def test_mask_schema_union_and_priority(sky_projection: SkyProjection) -> None:
    """The schema unions field, defect, source, and saturation planes."""
    fields = SceneFields(
        bbox=BBOX,
        mask_planes={"FIELD": "field plane", "SHARED": "field description"},
        defects=[
            Defect(
                bbox=Box.factory[1:3, 1:3],
                value=0.0 * u.nJy,
                mask_planes={"SHARED": "defect description", "DEFECT": "defect plane"},
            )
        ],
        saturation_level=100.0 * u.nJy,
    )
    scene = Scene(fields, sky_projection, sources=[BlankSource(Box.factory[5:8, 5:8])])
    schema = scene.mask_schema()
    assert schema.names == {"FIELD", "SHARED", "DEFECT", "BLANKED", "SATURATED"}
    assert schema.descriptions["SHARED"] == "field description"
    assert schema.descriptions["DEFECT"] == "defect plane"
    assert schema.dtype == np.dtype(np.uint8)
    assert scene.mask_schema(dtype=np.uint32).dtype == np.dtype(np.uint32)


def test_mask_schema_empty(sky_projection: SkyProjection) -> None:
    """A schema with no planes holds a single None placeholder."""
    scene = Scene(SceneFields(bbox=BBOX), sky_projection)
    assert list(scene.mask_schema()) == [None]


def test_point_source_pixel_position(sky_projection: SkyProjection) -> None:
    """pixel_position round-trips the position used to construct the source."""
    source = _make_source(sky_projection, 32.2, 31.8, 100.0 * u.nJy)
    position = source.pixel_position(sky_projection)
    assert position.x == pytest.approx(32.2)
    assert position.y == pytest.approx(31.8)


def test_point_source_render(sky_projection: SkyProjection) -> None:
    """Rendering a point source gives the stellar stamp scaled by its flux."""
    source = _make_source(sky_projection, 32.2, 31.8, 500.0 * u.nJy)
    psf = GaussianPointSpreadFunction(sigma=1.7, bounds=BBOX, stamp_size=25)
    mask = Mask(0, schema=MaskSchema([]), bbox=BBOX)
    rendered = source.render(sky_projection, psf, mask)
    assert rendered.bbox == psf.compute_stellar_bbox(x=32.2, y=31.8)
    assert rendered.unit == u.nJy
    assert rendered.array.sum() == pytest.approx(500.0, rel=1e-7)


def test_render_sources_basic(sky_projection: SkyProjection) -> None:
    """A point source renders at the right pixel with the right total flux."""
    source = _make_source(sky_projection, 32.2, 31.4, 1000.0 * u.nJy)
    scene = Scene(SceneFields(bbox=BBOX), sky_projection, sources=[source])
    image, mask = scene.render_sources()
    assert image.bbox == BBOX
    assert image.unit == u.nJy
    assert image.array.dtype == np.dtype(np.float32)
    assert mask.bbox == BBOX
    assert image.array.sum() == pytest.approx(1000.0, rel=1e-5)
    assert np.unravel_index(np.argmax(image.array), image.array.shape) == (31, 32)


def test_render_sources_clipped_at_edge(sky_projection: SkyProjection) -> None:
    """A source near the edge contributes only its in-scene pixels."""
    source = _make_source(sky_projection, 1.0, 1.0, 400.0 * u.nJy)
    scene = Scene(SceneFields(bbox=BBOX), sky_projection, sources=[source])
    image, _ = scene.render_sources()
    assert 0 < image.array.sum() < 400.0


def test_render_sources_skips_non_overlapping(sky_projection: SkyProjection) -> None:
    """A source with no overlap with the scene contributes nothing."""
    scene = Scene(SceneFields(bbox=BBOX), sky_projection)
    source = _make_source(sky_projection, 500.0, 500.0, 100.0 * u.nJy)
    image, _ = scene.render_sources(sources=[source])
    assert image.array.sum() == 0.0


def test_render_sources_additive(sky_projection: SkyProjection) -> None:
    """Overlapping sources render as the sum of their individual images."""
    source1 = _make_source(sky_projection, 20.0, 20.0, 1000.0 * u.nJy)
    source2 = _make_source(sky_projection, 21.5, 20.0, 300.0 * u.nJy)
    solo1 = Scene(SceneFields(bbox=BBOX), sky_projection, sources=[source1]).render_sources()[0]
    solo2 = Scene(SceneFields(bbox=BBOX), sky_projection, sources=[source2]).render_sources()[0]
    both = Scene(SceneFields(bbox=BBOX), sky_projection, sources=[source1, source2]).render_sources()[0]
    np.testing.assert_allclose(both.array, solo1.array + solo2.array, rtol=1e-6)


def test_render_sources_dtypes(sky_projection: SkyProjection) -> None:
    """image_dtype and mask_dtype set the planes' data types."""
    scene = Scene(SceneFields(bbox=BBOX), sky_projection)
    image, mask = scene.render_sources(image_dtype=np.float64, mask_dtype=np.uint32)
    assert image.array.dtype == np.dtype(np.float64)
    assert mask.array.dtype == np.dtype(np.uint32)


def test_render_sources_instrumental_flux(sky_projection: SkyProjection) -> None:
    """Instrumental-unit fluxes convert through the photometric scaling."""
    source = _make_source(sky_projection, 32.0, 32.0, 1000.0 * u.electron)
    scene = Scene(
        SceneFields(bbox=BBOX),
        sky_projection,
        sources=[source],
        photometric_factor=1000.0 * u.nJy / u.electron,
    )
    image, _ = scene.render_sources()
    assert image.unit == u.nJy
    assert image.array.sum() == pytest.approx(1e6, rel=1e-5)


def test_render_sources_source_mask_planes(sky_projection: SkyProjection) -> None:
    """Sources set their declared mask planes over their footprint."""
    # Planes of scene-level sources are appended to the schema automatically;
    # planes of per-call sources must be declared in mask_planes.
    box = Box.factory[5:9, 10:14]
    fields = SceneFields(bbox=BBOX, mask_planes={"BLANKED": "declared by the scene"})
    scene = Scene(fields, sky_projection)
    image, mask = scene.render_sources(sources=[BlankSource(box)])
    assert mask.get("BLANKED").sum() == box.area
    assert image[box].array == pytest.approx(1.0)
    assert "BLANKED" in mask.schema.names


def test_add_noise_variance_model(sky_projection: SkyProjection) -> None:
    """Without an rng the image is untouched and variance is bg + gain*flux."""
    fields = SceneFields(bbox=BBOX, bg_noise_variance=25.0 * u.nJy**2, source_noise_gain=2.0 * u.nJy)
    scene = Scene(
        fields,
        sky_projection,
        sources=[_make_source(sky_projection, 32.0, 32.0, 1000.0 * u.nJy)],
    )
    image, mask = scene.render_sources()
    clean = image.array.copy()
    masked_image = scene.add_noise(image, mask)
    np.testing.assert_array_equal(masked_image.image.array, clean)
    assert masked_image.variance.unit == u.nJy**2
    assert masked_image.variance.array.dtype == np.dtype(np.float32)
    np.testing.assert_allclose(masked_image.variance.array, 25.0 + 2.0 * clean, rtol=1e-6)
    assert np.shares_memory(masked_image.mask.array, mask.array)


def test_add_noise_dimensionless_gain(sky_projection: SkyProjection) -> None:
    """A dimensionless gain multiplies flux values into the variance."""
    fields = SceneFields(bbox=BBOX, source_noise_gain=0.5 * u.dimensionless_unscaled)
    scene = Scene(
        fields,
        sky_projection,
        sources=[_make_source(sky_projection, 32.0, 32.0, 1000.0 * u.nJy)],
    )
    image, mask = scene.render_sources()
    clean = image.array.copy()
    masked_image = scene.add_noise(image, mask)
    np.testing.assert_allclose(masked_image.variance.array, 0.5 * clean, rtol=1e-6)


def test_add_noise_instrumental_gain_and_background(sky_projection: SkyProjection) -> None:
    """Instrumental-unit gain and background convert via the scaling field."""
    fields = SceneFields(
        bbox=BBOX,
        bg_noise_variance=100.0 * u.electron**2,
        source_noise_gain=1.0 * u.electron,
    )
    scene = Scene(
        fields,
        sky_projection,
        sources=[_make_source(sky_projection, 32.0, 32.0, 5000.0 * u.electron)],
        photometric_factor=1000.0 * u.nJy / u.electron,
    )
    image, mask = scene.render_sources()
    clean = image.array.copy()
    masked_image = scene.add_noise(image, mask)
    # Poisson in electrons, expressed in calibrated units: variance =
    # flux * gain * scaling for a calibrated image, and scaling**2 for the
    # background.
    np.testing.assert_allclose(masked_image.variance.array, 1e8 + 1000.0 * clean, rtol=1e-5)


def test_add_noise_reproducible(sky_projection: SkyProjection) -> None:
    """Noise is reproducible per seed and variance follows the clean image."""
    fields = SceneFields(bbox=BBOX, bg_noise_variance=25.0 * u.nJy**2)
    scene = Scene(
        fields,
        sky_projection,
        sources=[_make_source(sky_projection, 32.0, 32.0, 1000.0 * u.nJy)],
    )
    first = scene.render_scene(rng=np.random.default_rng(7))
    second = scene.render_scene(rng=np.random.default_rng(7))
    other = scene.render_scene(rng=np.random.default_rng(8))
    clean = scene.render_scene()
    np.testing.assert_array_equal(first.image.array, second.image.array)
    assert not np.array_equal(first.image.array, other.image.array)
    # The variance plane models the noise-free flux, not the noisy image.
    np.testing.assert_array_equal(first.variance.array, clean.variance.array)
    assert not np.array_equal(first.image.array, clean.image.array)


def test_add_defects_saturation(sky_projection: SkyProjection) -> None:
    """Saturation clips bright pixels and sets its mask plane there."""
    fields = SceneFields(bbox=BBOX, saturation_level=10.0 * u.nJy)
    scene = Scene(
        fields,
        sky_projection,
        sources=[_make_source(sky_projection, 32.0, 32.0, 1e5 * u.nJy)],
    )
    clean, _ = scene.render_sources()
    over = clean.array > 10.0
    masked_image = scene.render_scene()
    assert over.sum() > 0
    assert masked_image.image.array[over].max() == pytest.approx(10.0)
    assert masked_image.image.array[~over] == pytest.approx(clean.array[~over])
    np.testing.assert_array_equal(masked_image.mask.get("SATURATED"), over)


def test_add_defects_rect(sky_projection: SkyProjection) -> None:
    """A defect sets image, variance, and mask planes over its bbox."""
    box = Box.factory[5:10, 5:10]
    fields = SceneFields(
        bbox=BBOX,
        defects=[
            Defect(
                bbox=box,
                value=0.5 * u.nJy,
                variance=3.0 * u.nJy**2,
                mask_planes={"BAD": "bad pixels"},
            )
        ],
    )
    # A BlankSource overlapping the defect verifies that defect planes are
    # unioned with (not replacing) existing mask bits.
    blank_box = Box.factory[4:12, 4:12]
    scene = Scene(fields, sky_projection, sources=[BlankSource(blank_box)])
    clean, _ = scene.render_sources()
    masked_image = scene.render_scene()
    assert masked_image.image[box].array == pytest.approx(0.5)
    assert masked_image.variance[box].array == pytest.approx(3.0)
    outside = np.ones(BBOX.shape, dtype=bool)
    outside[box.slice_within(BBOX)] = False
    np.testing.assert_array_equal(masked_image.image.array[outside], clean.array[outside])
    assert masked_image.mask.get("BAD").sum() == box.area
    np.testing.assert_array_equal(masked_image.mask.get("BLANKED"), clean.array > 0.5)


def test_add_defects_instrumental_values(sky_projection: SkyProjection) -> None:
    """Defect values and variances convert through the photometric scaling."""
    box = Box.factory[5:10, 5:10]
    fields = SceneFields(
        bbox=BBOX,
        defects=[Defect(bbox=box, value=2.0 * u.electron, variance=4.0 * u.electron**2)],
    )
    scene = Scene(fields, sky_projection, photometric_factor=1000.0 * u.nJy / u.electron)
    masked_image = scene.render_scene()
    assert masked_image.image[box].array == pytest.approx(2000.0)
    assert masked_image.variance[box].array == pytest.approx(4e6)


def test_add_defects_saturation_before_defects(sky_projection: SkyProjection) -> None:
    """Defect values survive even where they exceed the saturation level."""
    defect_box = Box.factory[31:34, 31:34]
    fields = SceneFields(
        bbox=BBOX,
        saturation_level=10.0 * u.nJy,
        defects=[Defect(bbox=defect_box, value=100.0 * u.nJy)],
    )
    scene = Scene(
        fields,
        sky_projection,
        sources=[_make_source(sky_projection, 32.0, 32.0, 1e5 * u.nJy)],
    )
    masked_image = scene.render_scene()
    # The defect value survives even though it exceeds the saturation level,
    # which only holds if saturation ran before the defect was applied.
    assert masked_image.image[defect_box].array == pytest.approx(100.0)
    # Away from the defect, the star is still clipped by saturation.
    assert masked_image.image.array[32, 35] == pytest.approx(10.0)


def test_render_scene_matches_pipeline(sky_projection: SkyProjection) -> None:
    """render_scene equals the staged render, noise, and defect calls."""
    fields = SceneFields(
        bbox=BBOX,
        bg_noise_variance=25.0 * u.nJy**2,
        source_noise_gain=1.0 * u.nJy,
        saturation_level=100.0 * u.nJy,
        defects=[Defect(bbox=Box.factory[5:10, 5:10], value=0.5 * u.nJy, mask_planes={"BAD": "bad"})],
    )
    scene = Scene(
        fields,
        sky_projection,
        sources=[_make_source(sky_projection, 32.0, 32.0, 1e4 * u.nJy)],
    )
    combined = scene.render_scene(rng=np.random.default_rng(3))
    image, mask = scene.render_sources()
    staged = scene.add_noise(image, mask, rng=np.random.default_rng(3))
    scene.add_defects(staged)
    np.testing.assert_array_equal(combined.image.array, staged.image.array)
    np.testing.assert_array_equal(combined.variance.array, staged.variance.array)
    np.testing.assert_array_equal(combined.mask.array, staged.mask.array)


def test_bg_noise_variance_default() -> None:
    """bg_noise_variance defaults to zero in the scene units."""
    assert SceneFields(bbox=BBOX).bg_noise_variance == 0.0 * u.nJy**2
    assert SceneFields(bbox=BBOX, unit=u.electron).bg_noise_variance == 0.0 * u.electron**2
    assert SceneFields(bbox=BBOX, unit="electron").bg_noise_variance == 0.0 * u.electron**2
    assert SceneFields(bbox=BBOX, bg_noise_variance=None).bg_noise_variance == 0.0 * u.nJy**2


def test_scene_fields_json_roundtrip() -> None:
    """SceneFields survives a JSON serialization round trip."""
    fields = SceneFields(
        bbox=BBOX,
        unit=u.nJy,
        bg_noise_variance=25.0 * u.nJy**2,
        source_noise_gain=0.25 * u.dimensionless_unscaled,
        saturation_level=1000.0 * u.nJy,
        saturation_plane=MaskPlane("MY_SATURATED", "custom saturation plane"),
        defects=[
            Defect(
                bbox=Box.factory[5:10, 5:10],
                value=0.5 * u.nJy,
                variance=3.0 * u.nJy**2,
                mask_planes={"BAD": "bad pixels"},
            )
        ],
        mask_planes={"FIELD": "field plane"},
    )
    assert SceneFields.model_validate(fields.model_dump(mode="json")) == fields


def test_field_forwarding(sky_projection: SkyProjection) -> None:
    """Scene properties expose the SceneFields objects themselves."""
    fields = SceneFields(
        bbox=BBOX,
        bg_noise_variance=25.0 * u.nJy**2,
        saturation_level=1000.0 * u.nJy,
        defects=[Defect(bbox=Box.factory[5:10, 5:10], value=0.5 * u.nJy)],
        mask_planes={"FIELD": "field plane"},
    )
    scene = Scene(fields, sky_projection)
    assert scene.bbox is fields.bbox
    assert scene.unit is fields.unit
    assert scene.bg_noise_variance is fields.bg_noise_variance
    assert scene.source_noise_gain is fields.source_noise_gain
    assert scene.saturation_level is fields.saturation_level
    assert scene.saturation_plane is fields.saturation_plane
    assert scene.defects is fields.defects
    assert scene.mask_planes is fields.mask_planes


def test_field_mutation(sky_projection: SkyProjection) -> None:
    """Mutable properties feed the live field reads of the next render."""
    scene = Scene(
        SceneFields(bbox=BBOX, unit=u.uJy),
        sky_projection,
        sources=[_make_source(sky_projection, 32.0, 32.0, 1e4 * u.nJy)],
    )
    scene.saturation_level = 100.0 * u.nJy
    scene.saturation_plane = MaskPlane("CLIPPED", "clipped by test")
    scene.defects = [Defect(bbox=Box.factory[5:7, 5:7], value=0.25 * u.nJy, mask_planes={"BAD": "bad"})]
    scene.mask_planes = {"EXTRA": "added after construction"}
    masked_image = scene.render_scene()
    assert masked_image.unit == u.uJy
    assert masked_image.variance.unit == u.uJy**2
    assert masked_image.mask.schema.names == {"CLIPPED", "BAD", "EXTRA"}
    assert masked_image.mask.get("CLIPPED").sum() > 0
    # 100 nJy in microjansky is 0.1; 0.25 nJy is 2.5e-4.
    assert masked_image.image.array[masked_image.mask.get("CLIPPED")].max() == pytest.approx(0.1)
    assert masked_image.mask.get("BAD").sum() == 4
    assert masked_image.image[Box.factory[5:7, 5:7]].array == pytest.approx(2.5e-4)


def test_read_only_attributes(sky_projection: SkyProjection) -> None:
    """Structural attributes reject assignment."""
    scene = Scene(SceneFields(bbox=BBOX), sky_projection, photometric_factor=1000.0 * u.nJy / u.electron)
    with pytest.raises(AttributeError):
        scene.bbox = BBOX
    with pytest.raises(AttributeError):
        scene.unit = u.electron
    with pytest.raises(AttributeError):
        scene.psf = scene.psf
    with pytest.raises(AttributeError):
        scene.photometric_scaling = scene.photometric_scaling
