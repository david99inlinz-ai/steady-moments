import io
import json
import random
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from steady_moments import State, read_state, summary


def build(xs):
    state = State()
    for x in xs:
        state.add(x, False)
    return state


def centered_reference(tokens):
    values = list(map(Fraction,tokens))
    n = len(values)
    mean = sum(values)/n
    centered = [v-mean for v in values]
    variance = sum(d*d for d in centered)/(n-1)
    third = sum(d**3 for d in centered)
    fourth = sum(d**4 for d in centered)
    if not variance:
        return 0,Fraction(0),Fraction(0)
    skew2 = (Fraction(n,(n-1)*(n-2))*third)**2 / variance**3
    kurt = Fraction(n*(n+1),(n-1)*(n-2)*(n-3))*fourth/variance**2 - Fraction(3*(n-1)**2,(n-2)*(n-3))
    return (third>0)-(third<0),skew2,kurt


class MomentTests(unittest.TestCase):
    def test_constants_and_small_samples(self):
        for value in ("0.1","0.5","1e120","-5e-120","0"):
            for n in (0,1,2,3,4,60):
                r = summary(build([value]*n),34,True)
                self.assertEqual(r["sample_skewness"],"0" if n>=3 else None)
                self.assertEqual(r["sample_excess_kurtosis"],"0" if n>=4 else None)
                self.assertEqual(r["constant"], True if n else None)

    def test_independent_centered_reference(self):
        for data in [(["0.1"]*59+["0.10000000000000000001"]),
                     ["1e120","-8e119","1e-120","-1e-120","0.5"],
                     ["10000000000000000.001","10000000000000000.002","10000000000000000.009","10000000000000000.001"],
                     ["-1e-110","0","2e-110"]*20,["3","-2","-5","8","-13"]]:
            truth = centered_reference(data)
            exact = summary(build(data),50,True)["exact"]
            self.assertEqual((exact["skew_sign"],Fraction(exact["skew_squared"]),Fraction(exact["excess_kurtosis"])),truth)

    def test_partition_order_and_merge_tree(self):
        rows = ["1e120","0.01","0","-0.0000001","-1.25","300"]*14
        target = build(rows).export()
        rng = random.Random(7)
        rng.shuffle(rows)
        for width in (1,6,13,84):
            pieces = [build(rows[i:i+width]) for i in range(0,len(rows),width)] + [build([])]
            rng.shuffle(pieces)
            while len(pieces)>1:
                first = pieces.pop(0)
                first.merge(pieces.pop(0))
                pieces.append(read_state(io.StringIO(json.dumps(first.export()))))
            self.assertEqual(pieces[0].export(),target)

    def test_exact_one_outlier(self):
        r = summary(build(["0.1"]*59+["0.10000000000000000001"]),14,True)
        self.assertEqual(r["exact"],{"skew_sign":1,"skew_squared":"60","excess_kurtosis":"60"})
        self.assertFalse(r["constant"])

    def test_invalid_data_and_parts(self):
        for token in ("NaN","Inf","1.2.3","1e121","", "NA","1"*65):
            with self.subTest(token=token), self.assertRaises(ValueError):
                build([token])
        for patch in ({"n":True},{"scale":185},{"power_sums":["0","0","0","9"]},{"format":"other"}):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                read_state(io.StringIO(json.dumps({**State().export(),**patch})))

    def test_cli_csv_stdin_files_and_serialized_merge(self):
        cli = [sys.executable,"-B",str(Path(__file__).with_name("steady_moments.py"))]
        def invoke(*args, stdin=""):
            return subprocess.run([*cli,*args],input=stdin,text=True,capture_output=True)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            csv_file = root/"data.csv"
            csv_file.write_text("name,x\na,0.1\nb,NA\n",encoding="utf-8-sig")
            first = invoke("partial","--column","x","--skip-missing",str(csv_file))
            self.assertEqual(first.returncode,0,first.stderr)
            part = root/"part.json"
            part.write_text(first.stdout,encoding="utf8")
            second = invoke("partial",stdin="0.1\n0.1\n0.2\n")
            merged = invoke("merge",str(part),"-","--exact",stdin=second.stdout)
            self.assertEqual(merged.returncode,0,merged.stderr)
            expected = invoke("summarize","--skip-missing","--exact",stdin="0.1\nNA\n0.1\n0.1\n0.2\n")
            self.assertEqual(json.loads(merged.stdout),json.loads(expected.stdout))
            self.assertEqual(json.loads(merged.stdout)["skipped"],1)
            self.assertEqual(invoke("summarize",stdin="NaN\n").returncode,2)
            self.assertEqual(invoke("merge",stdin="{}").returncode,2)

    def test_utf8_bom_on_stdin_csv_header(self):
        cli = [sys.executable, "-B", str(Path(__file__).with_name("steady_moments.py")), "summarize", "--column", "値"]
        result = subprocess.run(cli, input="値,label\r\n0.1,測試\r\n0.2,test\r\n".encode("utf-8-sig"),capture_output=True)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(json.loads(result.stdout)["count"],2)


if __name__ == "__main__":
    unittest.main()
