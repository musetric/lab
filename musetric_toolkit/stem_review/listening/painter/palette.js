const MAGMA = [
  [-0.002136485053939582, -0.000749655052795221, -0.005386127855323933],
  [0.2516605407371642, 0.6775232436837668, 2.494026599312351],
  [8.353717279216625, -3.577719514958484, 0.3144679030132573],
  [-27.66873308576866, 14.26473078096533, -13.64921318813922],
  [52.17613981234068, -27.94360607168351, 12.94416944238394],
  [-50.76852536473588, 29.04658282127291, 4.23415299384598],
  [18.65570506591883, -11.48977351997711, -5.601961508734096]
];

function magma() {
  const table = new Uint8ClampedArray(256 * 4).fill(255);
  for (let level = 0; level < 256; level++) {
    for (let channel = 0; channel < 3; channel++) {
      let value = 0;
      for (let power = MAGMA.length - 1; power >= 0; power--) value = value * (level / 255) + MAGMA[power][channel];
      table[level * 4 + channel] = Math.round(Math.min(1, Math.max(0, value)) * 255);
    }
  }
  return table;
}

export const PALETTE = magma();
