import { spawn as spawnChild } from 'node:child_process';
import fs from 'node:fs';

export const mine = (pid, command) => {
  const file = process.env.MINE_PIDS;
  if (file && pid) fs.appendFileSync(file, `${pid} ${command}\n`);
  return pid;
};

export const spawn = (command, ...rest) => {
  const child = spawnChild(command, ...rest);
  mine(child.pid, command);
  return child;
};
