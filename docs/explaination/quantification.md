# Quantification methods

This note describes the implemented calculations in `services/quantification_service/engine.py` and distinguishes them from the separate fovea-zone heuristic in the Flask interface.

## Optic-disc pixel scale

`quantify_lesions()` labels the optic-disc mask and uses its largest connected component. For a component with area \(A_{disc,px}\), it calculates the diameter of an equal-area circle:

\[
D_{disc,px}=2\sqrt{\frac{A_{disc,px}}{\pi}}
\]

The implementation assumes an optic-disc diameter of 1.8 mm:

\[
s=\frac{1.8}{D_{disc,px}}\quad\text{mm/pixel}
\]

This single scale assumes square pixels and does not use camera metadata or correct for ocular magnification.

## Lesion area and components

For each lesion mask, the total positive pixel count \(A_{lesion,px}\) is converted as:

\[
A_{lesion,mm^2}=A_{lesion,px}\,s^2
\]

Connected components are labeled with `scipy.ndimage.label`. Component filtering is used for lesion counts, largest-component area, and centroid-based distance summaries:

| Target | Minimum component size |
| --- | ---: |
| Hard exudates | 10 pixels |
| Soft exudates | 10 pixels |
| Haemorrhages | 5 pixels |
| Microaneurysms | 3 pixels |

Important implementation detail: total mask area is measured before component filtering. Thus the reported total area can include pixels from components that do not contribute to the filtered component count or distance statistics.

## Centroids and optic-disc distance

The component centroid is the arithmetic mean of its pixel row and column coordinates. For a lesion component centroid \((r_l,c_l)\), optic-disc centroid \((r_d,c_d)\), and scale \(s\):

\[
d_{disc,mm}=\sqrt{(r_l-r_d)^2+(c_l-c_d)^2}\,s
\]

The service reports the mean and minimum of these distances across retained components. These are centroid-to-centroid distances, not distances to the optic-disc boundary.

If a macula mask is explicitly supplied to `quantify_lesions()`, the service also calculates centroid distances to the largest connected macula-mask component using the same Euclidean formula and pixel scale. A macula mask is optional; the service does not detect one.

## Interface fovea estimate and zones

The Flask interface has a separate geometric estimate in `services/frontend_service/frontend_app/app.py`; it does not use a trained fovea landmark detector. Let the optic-disc center be \((x_d,y_d)\), radius \(r\), and image width \(W\). The interface:

- infers laterality from whether \(x_d < W/2\);
- offsets the estimated fovea \(2.5r\) horizontally toward the temporal side;
- offsets it \(0.5r\) downward in image coordinates.

For each lesion-component centroid \((x_l,y_l)\), its distance in disc diameters is:

\[
d_{DD}=\frac{\sqrt{(x_l-x_f)^2+(y_l-y_f)^2}}{2r}
\]

The interface groups components as central (≤1 DD), parafoveal (1–2 DD), perifoveal (2–3 DD), and peripheral (>3 DD). These are heuristic display zones, not validated clinical risk categories. The fixed offset and image-half laterality rule may be inaccurate for atypical anatomy, rotated images, or nonstandard image framing.

## Interpretation

All measurements depend on predicted masks and the 1.8 mm optic-disc assumption. Errors in optic-disc segmentation affect both physical area and distance; lesion segmentation errors affect component counts, centroids, and zone assignment. The outputs are intended for research and visualization, not diagnosis or care decisions.
