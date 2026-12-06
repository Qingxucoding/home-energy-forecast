"""One preregistered, source-date-only annual representation. No timezone assignment."""
import calendar
from datetime import datetime
import numpy as np

def annual_fraction(clock):
    t=datetime.fromisoformat(str(clock))
    if t.tzinfo is not None:
        raise ValueError('Expected inherited naive source clock')
    return (t.date().toordinal()-datetime(t.year,1,1).date().toordinal())/(366 if calendar.isleap(t.year) else 365)

def features(clocks):
    phase=np.asarray([annual_fraction(c) for c in clocks],dtype=np.float64)
    return np.column_stack((np.sin(2*np.pi*phase),np.cos(2*np.pi*phase)))
