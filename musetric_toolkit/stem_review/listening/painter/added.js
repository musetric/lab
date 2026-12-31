export function added(sounds, from, count) {
  const sum = new Float32Array(count);
  for (const { samples, level } of sounds) {
    const end = Math.min(count, samples.length - from);
    for (let index = Math.max(0, -from); index < end; index++) sum[index] += level * samples[from + index];
  }
  return sum;
}
