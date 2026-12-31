fetch('data/clips/layers.json', { cache: 'no-store' })
  .then(async (response) => postMessage({ status: response.status, index: response.ok ? await response.json() : null }))
  .catch((error) => postMessage({ problem: error.message }));
