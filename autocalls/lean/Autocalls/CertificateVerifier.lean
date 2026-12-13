/-
Standalone exact rational certificate verifier in Lean 4.
Reads `static.csv` and `dynamic.csv`, verifies continuity, concavity,
and all 1,080 pathwise cash-flow inequalities using exact `Rat` arithmetic.
-/

import Std.Data.HashMap
import Autocalls.Basic

namespace Autocalls

def trimWs (s : String) : String :=
  let chars := s.toList.dropWhile Char.isWhitespace
  let rev := chars.reverse.dropWhile Char.isWhitespace
  String.ofList rev.reverse

def parseIntStrict (s : String) : Except String Int :=
  match (trimWs s).toInt? with
  | some n => .ok n
  | none => .error s!"Invalid integer: {s}"

def parseRatStrict (s : String) : Except String Rat := do
  let t := trimWs s
  match t.splitOn "/" with
  | [numStr] =>
    let n ← parseIntStrict numStr
    pure (n : Rat)
  | [numStr, denStr] =>
    let n ← parseIntStrict numStr
    let d ← parseIntStrict denStr
    if d == 0 then
      .error s!"Zero denominator in {s}"
    else
      pure ((n : Rat) / (d : Rat))
  | _ => .error s!"Invalid rational: {s}"

def parseCsvRows (content : String) : Except String (Array (Array Rat)) := do
  let lines := content.splitOn "\n"
    |>.map trimWs
    |>.filter (fun l => !l.isEmpty)
  match lines with
  | [] => .error "Empty CSV file"
  | _ :: body =>
    let mut rows : Array (Array Rat) := #[]
    for line in body do
      let cols := line.splitOn ","
      let mut parsed : Array Rat := #[]
      for c in cols do
        parsed := parsed.push (← parseRatStrict c)
      rows := rows.push parsed
    pure rows

def insertSortedUnique (xs : List Rat) (v : Rat) : List Rat :=
  match xs with
  | [] => [v]
  | h :: t =>
    if v == h then h :: t
    else if v < h then v :: h :: t
    else h :: insertSortedUnique t v

structure VerifyReport where
  staticCost : Rat
  initialReserve : Rat
  lowerBoundPer100 : Rat
  cashFlowTests : Nat
  nonzeroStatic : Nat

def verifyCsvContents (staticCsv dynamicCsv : String) : Except String VerifyReport := do
  let staticRows ← parseCsvRows staticCsv
  let dynamicRows ← parseCsvRows dynamicCsv

  let mut options : Std.HashMap (Nat × Rat) Rat := {}
  let mut optionsByDate : Std.HashMap Nat (Array (Rat × Rat)) := {}
  let mut staticCost : Rat := 0
  let mut nonzeroStatic : Nat := 0
  let mut knots : List Rat := [0, (3 : Rat) / 5, (3 : Rat) / 4, 1]

  for row in staticRows do
    if row.size != 5 then
      throw s!"Expected 5 columns in static.csv, got {row.size}"
    let iRat := row[0]!
    let k := row[1]!
    let bid := row[2]!
    let ask := row[3]!
    let w := row[4]!
    if iRat.den != 1 || iRat.num < 1 || iRat.num > 12 then
      throw s!"Invalid date in static.csv: {iRat}"
    let i : Nat := iRat.num.toNat
    if !(0 ≤ bid && bid ≤ ask) then
      throw s!"Invalid bid/ask ({bid}, {ask}) at ({i}, {k})"
    if options.contains (i, k) then
      throw s!"Duplicate option ({i}, {k})"
    options := options.insert (i, k) w
    let arr := optionsByDate.getD i #[]
    optionsByDate := optionsByDate.insert i (arr.push (k, w))
    if w != 0 then
      nonzeroStatic := nonzeroStatic + 1
    staticCost := staticCost + w * (if w > 0 then ask else bid)
    knots := insertSortedUnique knots k

  let mut dyn : Std.HashMap (Nat × Nat × Rat) (Rat × Rat) := {}
  for row in dynamicRows do
    if row.size != 5 then
      throw s!"Expected 5 columns in dynamic.csv, got {row.size}"
    let iRat := row[0]!
    let sRat := row[1]!
    let x := row[2]!
    let v := row[3]!
    let d := row[4]!
    if iRat.den != 1 || sRat.den != 1 || iRat.num < 0 || sRat.num < 0 then
      throw s!"Non-integer key in dynamic.csv: ({iRat}, {sRat})"
    let key : Nat × Nat × Rat := (iRat.num.toNat, sRat.num.toNat, x)
    if dyn.contains key then
      throw s!"Duplicate dynamic row {key}"
    dyn := dyn.insert key (v, d)

  let knotArr := knots.toArray
  let coupon : Rat := (7 : Rat) / 500
  let couponBarrier : Rat := (3 : Rat) / 4
  let kiBarrier : Rat := (3 : Rat) / 5
  let mut ntests : Nat := 0

  for i in [1:13] do
    let states : List Nat := if i ≤ 4 then [1] else [1, 0]
    let expiring := optionsByDate.getD i #[]
    for s in states do
      for j in [0:knotArr.size] do
        let x := knotArr[j]!
        let some (v, d) := dyn.get? (i, s, x)
          | throw s!"Missing dynamic row ({i}, {s}, {x})"
        if j > 0 then
          let z := knotArr[j - 1]!
          let some (aPrev, bPrev) := dyn.get? (i, s, z)
            | throw s!"Missing dynamic row ({i}, {s}, {z})"
          if !(v == aPrev + bPrev * (x - z)) then
            throw s!"Continuity failed at ({i}, {s}, {x})"
          if !(bPrev ≥ d) then
            throw s!"Concavity failed at ({i}, {s}, {x})"

        let evalFlow (y testSpot : Rat) : Except String Rat := do
          let mut cash : Rat := v + d * (y - x)
          for (k, w) in expiring do
            cash := cash + w * callPayoff y k
          let alive : Nat := if s == 1 && (i < 4 || testSpot < 1) then 1 else 0
          if s == 1 && testSpot ≥ couponBarrier then
            cash := cash + coupon
          if i == 12 then
            if s == 1 && testSpot < kiBarrier then
              cash := cash - (1 - y)
          else
            let some (r, h) := dyn.get? (i + 1, alive, x)
              | throw s!"Missing next dynamic row ({i + 1}, {alive}, {x})"
            cash := cash - (r + h * (y - x))
          if !(cash ≥ 0) then
            throw s!"Negative cash flow {cash} at i={i}, s={s}, y={y}, test={testSpot}"
          pure cash

        let _ ← evalFlow x x
        ntests := ntests + 1
        if j + 1 < knotArr.size then
          let y := knotArr[j + 1]!
          let mid := (x + y) / 2
          let _ ← evalFlow x mid
          ntests := ntests + 1
          let _ ← evalFlow y mid
          ntests := ntests + 1
        else
          let atEnd ← evalFlow x (x + 1)
          ntests := ntests + 1
          let atNext ← evalFlow (x + 1) (x + 1)
          ntests := ntests + 1
          if !(atNext ≥ atEnd) then
            throw s!"Negative tail slope at ({i}, {s}, {x})"

  let some (initRes, _) := dyn.get? (1, 1, 1)
    | throw "Missing initial reserve row (1, 1, 1)"
  let totalCost := staticCost + initRes
  let bound := 100 * (1 - totalCost)
  pure {
    staticCost := staticCost
    initialReserve := initRes
    lowerBoundPer100 := bound
    cashFlowTests := ntests
    nonzeroStatic := nonzeroStatic
  }

end Autocalls
