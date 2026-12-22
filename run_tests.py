
import unittest
import sys


def run_all_tests():

    print("=" * 50)
    print("REVENUE FORECASTING - UNIT TESTS")
    print("=" * 50)

    loader = unittest.TestLoader()

    suite = loader.discover(
        start_dir=".",
        pattern="test_*.py"
    )

    runner = unittest.TextTestRunner(
        verbosity=2
    )

    result = runner.run(suite)

    print("\n" + "=" * 50)
    print("TEST SUMMARY")
    print("=" * 50)

    print("Total Tests:", result.testsRun)
    print("Failures:", len(result.failures))
    print("Errors:", len(result.errors))
    print("Skipped:", len(result.skipped))

    if result.wasSuccessful():

        print("ALL TESTS PASSED")
        return 0

    else:

        print("SOME TESTS FAILED")
        return 1


if __name__ == "__main__":

    sys.exit(run_all_tests())
