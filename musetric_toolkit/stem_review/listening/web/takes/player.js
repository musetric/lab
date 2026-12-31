import { Player as LayeredPlayer } from './player-layers.js';
import { Player as TakePlayer } from './player-take.js';

let Used = TakePlayer;

export function withLayers(render) {
  Used = LayeredPlayer;
  try {
    return render();
  } finally {
    Used = TakePlayer;
  }
}

export class Player {
  constructor(id, params) {
    return new Used(id, params);
  }
}
