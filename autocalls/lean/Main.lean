import Autocalls.CertificateVerifier

def main (args : List String) : IO UInt32 := do
  let (staticPath, dynamicPath) :=
    match args with
    | [s, d] => (s, d)
    | _ => ("../data/static.csv", "../data/dynamic.csv")
  let staticCsv ← IO.FS.readFile staticPath
  let dynamicCsv ← IO.FS.readFile dynamicPath
  match Autocalls.verifyCsvContents staticCsv dynamicCsv with
  | .error msg =>
    IO.eprintln s!"Verification FAILED: {msg}"
    return 1
  | .ok rep =>
    IO.println s!"Static cost {rep.staticCost} reserve {rep.initialReserve} nonzero_calls {rep.nonzeroStatic} cash-flow tests {rep.cashFlowTests}"
    IO.println s!"Pathwise lower certificate per 100 {rep.lowerBoundPer100}"
    if rep.lowerBoundPer100 > (10042 : Rat) / 100 then
      return 0
    else
      IO.eprintln "Bound did not exceed 100.42"
      return 1
