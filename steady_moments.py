import argparse
import csv
import io
import json
import re
import sys
from contextlib import nullcontext
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

FORMAT = "steady-moments/v1"
MAX_ROWS = 2**63 - 1
TOKEN = re.compile(r"([+-]?)([0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE]([+-]?[0-9]{1,3}))?")


def parse_value(raw):
    text = raw.strip()
    match = TOKEN.fullmatch(text) if len(text) <= 72 else None
    if not match:
        raise ValueError("expected a finite ASCII decimal")
    sign, mantissa, exp = match.groups()
    exponent = int(exp or "0")
    whole, _, frac = mantissa.partition(".")
    digits = whole + frac
    if len(digits) > 64 or abs(exponent) > 120:
        raise ValueError("decimal exceeds 64 coefficient digits or exponent magnitude 120")
    significant = digits.rstrip("0")
    if not significant:
        return 0, 0
    power = exponent - len(frac) + len(digits) - len(significant)
    coefficient = int(significant) * (-1 if sign == "-" else 1)
    return coefficient * 10**max(power, 0), max(-power, 0)


class State:
    def __init__(self):
        self.n = self.skipped = self.scale = 0
        self.sums = [0, 0, 0, 0]

    def rescale(self, new):
        if new > self.scale:
            multiplier = 10**(new - self.scale)
            self.sums = [s * multiplier**k for k,s in enumerate(self.sums, 1)]
            self.scale = new

    def add(self, raw, skip_missing):
        if self.n + self.skipped >= MAX_ROWS:
            raise ValueError("row count exceeds supported range")
        if raw.strip() in ("", "NA"):
            if not skip_missing:
                raise ValueError("missing value; use --skip-missing to omit it")
            self.skipped += 1
            return
        value, scale = parse_value(raw)
        self.rescale(scale)
        x = value * 10**(self.scale - scale)
        term = x
        for i in range(4):
            self.sums[i] += term
            term *= x
        self.n += 1

    def merge(self, other):
        if self.n + self.skipped + other.n + other.skipped > MAX_ROWS:
            raise ValueError("combined row count exceeds supported range")
        self.rescale(other.scale)
        factor = 10**(self.scale - other.scale)
        for i,s in enumerate(other.sums):
            self.sums[i] += s * factor**(i+1)
        self.n += other.n
        self.skipped += other.skipped

    def export(self):
        return {"format":FORMAT,"n":self.n,"skipped":self.skipped,"scale":self.scale,
                "power_sums":[str(s) for s in self.sums]}

    def central(self):
        n = self.n
        a,b,c,d = self.sums
        return (n*b-a*a, n*n*c-3*n*a*b+2*a**3,
                n**3*d-4*n*n*a*c+6*n*a*a*b-3*a**4)


def unique_keys(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate partial-state field")
        obj[key] = value
    return obj


def read_state(stream):
    payload = stream.read(8193)
    if len(payload) > 8192:
        raise ValueError("partial state exceeds 8192 characters")
    data = json.loads(payload, object_pairs_hook=unique_keys)
    if not isinstance(data,dict) or set(data) != {"format","n","skipped","scale","power_sums"} or data["format"] != FORMAT:
        raise ValueError("invalid or unsupported partial-state format")
    n, skipped, scale = (data[k] for k in ("n","skipped","scale"))
    if not all(type(v) is int and v >= 0 for v in (n,skipped,scale)) or n+skipped > MAX_ROWS or scale > 184:
        raise ValueError("invalid state count or scale")
    raw = data["power_sums"]
    if not isinstance(raw,list) or len(raw)!=4 or not all(isinstance(v,str) and re.fullmatch(r"-?[0-9]{1,1500}",v) for v in raw):
        raise ValueError("invalid power sums")
    out = State()
    out.n,out.skipped,out.scale,out.sums = n,skipped,scale,list(map(int,raw))
    if any(abs(s) > n * 10**(k*(184+scale)) for k,s in enumerate(out.sums,1)):
        raise ValueError("power sum outside the supported input range")
    b,c,d = out.central()
    if (not n and any(out.sums)) or out.sums[1]<0 or out.sums[3]<0 or b<0 or d<0 or c*c>b*d or (b==0 and d!=0):
        raise ValueError("inconsistent partial-state moments")
    return out


def decimal_display(q, digits, square_root=False):
    with localcontext() as ctx:
        ctx.prec = digits + 20
        x = Decimal(q.numerator) / Decimal(q.denominator)
        if square_root:
            x = x.sqrt()
        ctx.prec = digits
        return str(+x)


def summary(state, digits, exact):
    n = state.n
    b,c,d = state.central()
    sk = ku = None
    if n >= 3:
        sk = Fraction(n*(n-1)*c*c, (n-2)**2*b**3) if b else Fraction(0)
    if n >= 4:
        ku = Fraction((n*n-1)*d-3*(n-1)**2*b*b,(n-2)*(n-3)*b*b) if b else Fraction(0)
    sign = (c>0)-(c<0)
    result = {"count":n,"skipped":state.skipped,"constant":bool(n and b==0) if n else None,
              "sample_skewness":None if sk is None else ("-" if sign<0 else "")+decimal_display(sk,digits,True),
              "sample_excess_kurtosis":None if ku is None else decimal_display(ku,digits)}
    if exact:
        result["exact"] = {"skew_sign": None if sk is None else sign,
                           "skew_squared":None if sk is None else str(sk),
                           "excess_kurtosis":None if ku is None else str(ku)}
    return result


def consume(stream, name, column, skip_missing, state):
    if column is None:
        rows = enumerate(stream,1)
    else:
        csvrows = csv.reader(stream,strict=True)
        names = next(csvrows,[])
        if len(names)!=len(set(names)) or column not in names:
            raise ValueError(f"{name}: expected unique headers including {column!r}")
        idx = names.index(column)
        def cells():
            for row in csvrows:
                if len(row)!=len(names):
                    raise ValueError(f"{name}:{csvrows.line_num}: invalid field count")
                yield csvrows.line_num,row[idx]
        rows = cells()
    for lineno,value in rows:
        try:
            state.add(value,skip_missing)
        except ValueError as error:
            raise ValueError(f"{name}:{lineno}: {error}") from error


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compute mergeable exact decimal power sums and bias-corrected sample moments.")
    commands = parser.add_subparsers(dest="command",required=True)
    for cmd in ("summarize","partial","merge"):
        p = commands.add_parser(cmd)
        p.add_argument("inputs",nargs="*",help="UTF-8 paths; - reads stdin (default)")
        if cmd!="merge":
            p.add_argument("--column",help="named column in a comma-delimited CSV")
            p.add_argument("--skip-missing",action="store_true",help="skip empty entries and literal NA")
        if cmd!="partial":
            p.add_argument("--digits",type=int,default=34,help="display precision (1..100 significant digits)")
            p.add_argument("--exact",action="store_true",help="include rational certificates")
        if cmd=="merge":
            p.add_argument("--partial",action="store_true",help="emit a merged partial state")
    args = parser.parse_args(argv)
    paths = args.inputs or ["-"]
    if paths.count("-")>1 or not 1 <= getattr(args,"digits",34) <= 100:
        parser.error("stdin can appear once; --digits must be 1..100")
    state = State()
    try:
        for name in paths:
            if name == "-" and isinstance(sys.stdin, io.TextIOWrapper):
                sys.stdin.reconfigure(encoding="utf-8-sig", newline="")
            resource = nullcontext(sys.stdin) if name=="-" else Path(name).open(encoding="utf-8-sig",newline="")
            with resource as stream:
                if args.command=="merge":
                    state.merge(read_state(stream))
                else:
                    consume(stream,name,args.column,args.skip_missing,state)
        if args.command=="partial" or getattr(args,"partial",False):
            result = state.export()
        else:
            result = summary(state,args.digits,args.exact)
    except (OSError,ValueError,csv.Error,RecursionError) as error:
        print(f"error: {error}",file=sys.stderr)
        return 2
    print(json.dumps(result,indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
