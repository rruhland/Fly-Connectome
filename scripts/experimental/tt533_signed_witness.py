"""The same strict signed-only verifier on all TT533 new payments and spoiled controls."""
from unittest.mock import patch
from . import tt529_native_witness as verifier
from . import tt533_coupled_course as course


if __name__=='__main__':
    with patch.object(verifier,'S',course):
        verifier.main()
