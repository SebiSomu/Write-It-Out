/**
 * Colours for the 12 × 12 feeling grid, after the How We Feel app: each quadrant has its own hue
 * family, deep at the outer corners and pale towards the centre of the grid, and every cell gets
 * a colour blended smoothly from its quadrant's four corner colours (bilinear, in plain sRGB,
 * which is how How We Feel's own blues turned out to be laid out: fitting four corners to 31
 * sampled cells of its blue quadrant leaves at most 2/255 error per channel). The red, green
 * and blue corners were fitted to pixels sampled from How We Feel screenshots (max 2/255 error
 * per channel over 31 blue, 33 red and 26 green cells); the yellow ones were picked by eye.
 *
 * Text on the cells is always dark ink, so each colour is lightened if needed until dark text
 * reaches a 4.5:1 contrast ratio (WCAG AA for normal text).
 */

type Corners = { tl: string; tr: string; bl: string; br: string; oklab?: boolean };

/** Corners in grid terms: tl = left column, top row of the quadrant, and so on. */
const CORNERS: Record<'unpleasant-high' | 'pleasant-high' | 'unpleasant-low' | 'pleasant-low', Corners> = {
    'unpleasant-high': { tl: '#E51942', tr: '#FE4434', bl: '#FE3377', br: '#FE8661' }, // enraged … uneasy
    'pleasant-high': { tl: '#FFA21F', tr: '#FFB800', bl: '#F6E07A', br: '#FBF84A', oklab: true }, // surprised … accomplished
    'unpleasant-low': { tl: '#708FFA', tr: '#81D5FF', bl: '#0185FD', br: '#00C8FD' },  // disgusted … helpless
    'pleasant-low': { tl: '#94FEAD', tr: '#4DFE82', bl: '#01EBD0', br: '#01E667' },    // calm … serene
};

export const CELL_INK = '#000000';
const MIN_CONTRAST = 4.5;

const toLinear = (c: number) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);

type Rgb = [number, number, number]; // 0–255, gamma-encoded (sRGB)

const parse = (hex: string): Rgb => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16)) as Rgb;
const luminance = ([r, g, b]: Rgb) => 0.2126 * toLinear(r / 255) + 0.7152 * toLinear(g / 255) + 0.0722 * toLinear(b / 255);
const inkLum = luminance(parse(CELL_INK));
export const contrastWithInk = (rgb: Rgb) => (luminance(rgb) + 0.05) / (inkLum + 0.05);

const fromLinear = (c: number) => (c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055);
type Lab = [number, number, number];

function rgbToLab(rgb: Rgb): Lab {
    const [r, g, b] = rgb.map((c) => toLinear(c / 255));
    const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
    const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
    const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
    return [
        0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s,
        1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s,
    ];
}

function labToRgb([L, a, b]: Lab): Rgb {
    const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3;
    const m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3;
    const s = (L - 0.0894841775 * a - 1.291485548 * b) ** 3;
    return [
        4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s,
    ].map((c) => 255 * fromLinear(Math.min(1, Math.max(0, c)))) as Rgb;
}

const mix = (a: Rgb, b: Rgb, t: number): Rgb => [0, 1, 2].map((i) => a[i] + (b[i] - a[i]) * t) as Rgb;
const toHex = (rgb: Rgb) => '#' + rgb.map((c) => Math.round(c).toString(16).padStart(2, '0')).join('');

/** Background colour of the cell at (col, row), 1-based; size is the grid's side (12). */
export function cellColor(col: number, row: number, size = 12): string {
    const half = size / 2;
    const pleasant = col > half, high = row > half;
    const corners = CORNERS[`${pleasant ? 'pleasant' : 'unpleasant'}-${high ? 'high' : 'low'}` as keyof typeof CORNERS];
    const c0 = pleasant ? half + 1 : 1, r0 = high ? half + 1 : 1; // the quadrant's first column / row
    const tx = (col - c0) / (half - 1);                           // 0 at its left column, 1 at its right
    const ty = (row - r0) / (half - 1);                           // 0 at its bottom row, 1 at its top
    // Yellow is blended in OKLab (it was tuned that way by eye); the other quadrants in plain sRGB.
    const blend = corners.oklab
        ? (a: Rgb, b: Rgb, t: number) => labToRgb(mix(rgbToLab(a), rgbToLab(b), t) as Lab)
        : mix;
    const top = blend(parse(corners.tl), parse(corners.tr), tx);
    const bottom = blend(parse(corners.bl), parse(corners.br), tx);
    let rgb = blend(bottom, top, ty);
    for (let i = 0; i < 60 && contrastWithInk(rgb) < MIN_CONTRAST; i++) rgb = mix(rgb, [255, 255, 255], 0.03);
    return toHex(rgb);
}
