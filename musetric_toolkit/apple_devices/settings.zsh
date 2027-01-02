need() {
  local name
  for name; do
    [[ -n ${(P)name:-} ]] && continue
    print -u2 "$name is not set: give it in the environment or in settings.env of APPLE_DEVICES_HOME"
    exit 2
  done
}

need APPLE_DEVICES_HOME
export APPLE_DEVICES_HOME=${APPLE_DEVICES_HOME:A}

if [[ -f $APPLE_DEVICES_HOME/settings.env ]]; then
  while IFS='=' read -r key value; do
    [[ $key =~ '^[A-Z_]+$' && -z ${(P)key:-} ]] && export "$key=$value"
  done < $APPLE_DEVICES_HOME/settings.env
  unset key value
fi
