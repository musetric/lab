function seconds(time, part) {
  split(time, part, ":")
  return part[1] * 3600 + part[2] * 60 + part[3]
}

FNR == NR {
  ended[$3] = seconds($1)
  freed[FNR] = seconds($1)
  next
}

{
  names[++count] = $1
  here[$1] = $2
}

END {
  for (i = 1; i <= count; i++) {
    name = names[i]
    begun = i <= threads ? seconds(start) : freed[i - threads]
    if (name in ended) printf "%7.2f %7.2f %s\n", ended[name] - begun, here[name], name
  }
}
