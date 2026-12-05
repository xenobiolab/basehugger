"""
Unit tests for the reference, XNA and BED handling used by `basehugger.py prepare`.
No GPU, Dorado or sequencing data needed.

    python -m unittest discover tests -v
"""
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pysam  # noqa: E402

from lib import bh_xna  # noqa: E402
from lib.bh_prepare import scan_reference, split_bam_by_reference, write_window_beds  # noqa: E402


def write_fasta(directory, records, name='ref.fa'):
    path = os.path.join(directory, name)
    with open(path, 'w') as handle:
        for header, sequence in records:
            handle.write(f'>{header}\n{sequence}\n')
    return path


def read_bed(path):
    if path is None:
        return []
    with open(path) as handle:
        return [line.rstrip('\n').split('\t') for line in handle if line.strip()]


SEQ90 = 'A' * 90


class ResolveXna(unittest.TestCase):
    """bh_xna.resolve: which UB is labeled and on which strand."""

    def test_ub_in_reference(self):
        x = bh_xna.resolve(None, {'B'})
        self.assertEqual((x['name'], x['letter'], x['strand']), ('B', 'B', '+'))

    def test_partner_uses_reverse_strand(self):
        x = bh_xna.resolve('Sn', {'B'})
        self.assertEqual((x['letter'], x['strand']), ('S', '-'))

    def test_p_alone_is_p(self):
        x = bh_xna.resolve(None, {'P'})
        self.assertEqual((x['name'], x['letter'], x['strand']), ('P', 'P', '+'))

    def test_x_alone_is_diol_px(self):
        x = bh_xna.resolve(None, {'X'})
        self.assertEqual((x['name'], x['letter'], x['strand']), ('Diol-Px', 'X', '+'))

    def test_zn_on_p_reference(self):
        x = bh_xna.resolve('Zn', {'P'})
        self.assertEqual((x['letter'], x['strand']), ('Z', '-'))

    def test_ds_on_diol_px_reference(self):
        x = bh_xna.resolve('Ds', {'X'})
        self.assertEqual((x['letter'], x['strand']), ('D', '-'))

    def test_diol_px_not_found_on_p_reference(self):
        with self.assertRaises(ValueError):
            bh_xna.resolve('Diol-Px', {'P'})

    def test_every_letter_has_a_partner_in_the_pair_list(self):
        """Reverse-strand reads convert every header letter, so mixed chemistries must not fail."""
        sys.path.insert(0, os.path.join(ROOT, 'lib', 'xr_scripts'))
        from xr_tools import xna_base_rc
        pairs = bh_xna.pair_list()
        for name, (letter, partner) in bh_xna.XNA_TABLE.items():
            self.assertEqual(xna_base_rc(letter, pairs), bh_xna.letter(partner), name)

    def test_mixed_p_z_d_x_reference(self):
        for xna, strand in (('P', '+'), ('Zn', '+'), ('Ds', '+'), ('Diol-Px', '+')):
            self.assertEqual(bh_xna.resolve(xna, {'P', 'Z', 'D', 'X'})['strand'], strand)
        self.assertEqual(bh_xna.resolve('Zn', {'P', 'X'})['strand'], '-')

    def test_px_shorthand_rejected(self):
        for value in ('Px', 'Pxd'):
            with self.assertRaises(ValueError):
                bh_xna.canonical_name(value)

    def test_letter_aliases(self):
        self.assertEqual([bh_xna.canonical_name(v) for v in ('S', 'z', 'D', 'X', 'diol-px')],
                         ['Sn', 'Zn', 'Ds', 'Diol-Px', 'Diol-Px'])

    def test_two_types_need_xna(self):
        with self.assertRaises(ValueError):
            bh_xna.resolve(None, {'B', 'P'})
        self.assertEqual(bh_xna.resolve('B', {'B', 'P'})['strand'], '+')

    def test_ub_absent(self):
        with self.assertRaises(ValueError):
            bh_xna.resolve('Ds', {'B'})

    def test_ub_absent_with_strand_labels_anyway(self):
        x = bh_xna.resolve('Ds', {'B'}, '+')
        self.assertEqual((x['name'], x['letter'], x['strand']), ('Ds', 'D', '+'))

    def test_strand_overrides_the_reference(self):
        x = bh_xna.resolve('Sn', {'B'}, '+')
        self.assertEqual((x['letter'], x['strand'], x['implied_strand']), ('S', '+', '-'))
        self.assertEqual(bh_xna.resolve(None, {'B'}, '-')['strand'], '-')

    def test_no_ub_in_reference(self):
        x = bh_xna.resolve(None, set())
        self.assertEqual((x['name'], x['letter'], x['strand']), (None, None, '+'))
        x = bh_xna.resolve('B', set(), '-')
        self.assertEqual((x['name'], x['letter'], x['strand']), ('B', 'B', '-'))

    def test_bad_strand(self):
        with self.assertRaises(ValueError):
            bh_xna.resolve('B', {'B'}, 'fwd')


class ScanReference(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def test_plain_single_ub(self):
        path = write_fasta(self.dir, [('r', 'ACGTBACGT')])
        self.assertEqual(scan_reference(path), (False, {'B'}))

    def test_plain_records_with_different_ubs(self):
        path = write_fasta(self.dir, [('r1', 'ACGTBACGT'), ('r2', 'ACGTPACGT')])
        self.assertEqual(scan_reference(path), (False, {'B', 'P'}))

    def test_plain_two_types_in_one_record(self):
        path = write_fasta(self.dir, [('r', 'ACBGTPACGT')])
        self.assertEqual(scan_reference(path), (False, {'B', 'P'}))

    def test_no_ub(self):
        path = write_fasta(self.dir, [('r', 'ACGTACGT')])
        self.assertEqual(scan_reference(path), (False, set()))

    def test_xfasta(self):
        path = write_fasta(self.dir, [('r+XPOS[B:4-B:9]', 'ACGTNACGTNA')])
        self.assertEqual(scan_reference(path), (True, {'B'}))


class WindowBeds(unittest.TestCase):
    """write_window_beds: single UB, several UBs, records without a UB, several references."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.prefix = os.path.join(self.dir, 'run_B_window')

    def tearDown(self):
        self.tmp.cleanup()

    def beds(self, records, letter='B', strand='+', chunk_range=20, shift=0):
        path = write_fasta(self.dir, records, 'x.fa')
        return write_window_beds(path, self.prefix, letter, strand, chunk_range, shift)

    def test_single_ub(self):
        (w,) = self.beds([('ref+XPOS[B:45]', SEQ90)])
        self.assertEqual((w['start'], w['end']), (25, 66))
        self.assertEqual(read_bed(w['xna_bed']), [['ref+XPOS[B:45]', '45', '46', 'B', '0', '+']])
        self.assertEqual([r[1:3] for r in read_bed(w['dna_bed'])], [['25', '45'], ['46', '66']])
        self.assertEqual((w['max_xna'], w['max_dna']), (1, 40))

    def test_several_ubs_same_type(self):
        (w,) = self.beds([('ref+XPOS[B:30-B:50]', SEQ90)], chunk_range=5)
        self.assertEqual((w['start'], w['end']), (25, 56))
        self.assertEqual([r[1:3] for r in read_bed(w['xna_bed'])], [['30', '31'], ['50', '51']])
        self.assertEqual([r[1:3] for r in read_bed(w['dna_bed'])], [['25', '30'], ['31', '50'], ['51', '56']])
        self.assertEqual((w['max_xna'], w['max_dna']), (2, 29))

    def test_adjacent_ubs_merge_into_one_interval(self):
        (w,) = self.beds([('ref+XPOS[B:45-B:46]', SEQ90)], chunk_range=2)
        self.assertEqual([r[1:3] for r in read_bed(w['xna_bed'])], [['45', '47']])

    def test_record_without_ub_is_centred(self):
        no_ub, ub = self.beds([('no_ub', SEQ90), ('ref+XPOS[B:45]', SEQ90)], chunk_range=5)
        self.assertEqual((no_ub['centred'], no_ub['start'], no_ub['end']), (True, 40, 51))
        self.assertEqual([r[1:4] for r in read_bed(no_ub['xna_bed'])], [['45', '46', 'B']])
        self.assertFalse(ub['centred'])

    def test_centre_of_odd_length_and_shift(self):
        (w,) = self.beds([('r', 'A' * 21)], chunk_range=3, shift=2)
        self.assertEqual((w['xna_positions'], w['start'], w['end']), ([10], 9, 16))

    def test_no_ub_and_no_label_is_all_dna(self):
        (w,) = self.beds([('no_ub', SEQ90)], letter=None, chunk_range=5)
        self.assertIsNone(w['xna_bed'])
        self.assertEqual([r[1:3] for r in read_bed(w['dna_bed'])], [['40', '51']])

    def test_several_references_get_separate_beds(self):
        windows = self.beds([('r1+XPOS[B:45]', SEQ90), ('r2+XPOS[B:20]', SEQ90)], chunk_range=5)
        self.assertEqual([w['tag'] for w in windows], ['r1', 'r2'])
        self.assertNotEqual(windows[0]['xna_bed'], windows[1]['xna_bed'])
        for w in windows:
            for bed in (w['xna_bed'], w['dna_bed']):
                self.assertEqual({row[0] for row in read_bed(bed)}, {w['reference']})

    def test_reference_names_that_collide_fail(self):
        with self.assertRaises(ValueError):
            self.beds([('r1+XPOS[B:45]', SEQ90), ('r1+XPOS[B:20]', SEQ90)])

    def test_reverse_strand(self):
        (w,) = self.beds([('ref+XPOS[B:45]', SEQ90)], strand='-')
        self.assertEqual({row[5] for row in read_bed(w['xna_bed']) + read_bed(w['dna_bed'])}, {'-'})

    def test_shift_follows_read_orientation(self):
        (fwd,) = self.beds([('ref+XPOS[B:45]', SEQ90)], chunk_range=5, shift=3)
        (rev,) = self.beds([('ref+XPOS[B:45]', SEQ90)], strand='-', chunk_range=5, shift=3)
        self.assertEqual((fwd['start'], fwd['end']), (43, 54))
        self.assertEqual((rev['start'], rev['end']), (37, 48))

    def test_window_clipped_at_reference_ends(self):
        (w,) = self.beds([('ref+XPOS[B:3]', 'A' * 10)], chunk_range=5)
        self.assertEqual((w['start'], w['end']), (0, 9))

    def test_range_zero_has_no_dna_bed(self):
        (w,) = self.beds([('ref+XPOS[B:45]', SEQ90)], chunk_range=0)
        self.assertIsNone(w['dna_bed'])
        self.assertEqual(w['max_xna'], 1)

    def test_other_ub_in_window_is_labelled_as_the_chosen_ub(self):
        (w,) = self.beds([('ref+XPOS[B:30-P:40-B:50]', SEQ90)], chunk_range=5)
        self.assertEqual((w['start'], w['end']), (25, 56))
        self.assertEqual([r[1:4] for r in read_bed(w['xna_bed'])],
                         [['30', '31', 'B'], ['40', '41', 'B'], ['50', '51', 'B']])
        self.assertNotIn(['40', '41'], [r[1:3] for r in read_bed(w['dna_bed'])])
        self.assertEqual((w['max_xna'], w['max_dna'], w['xna_positions']), (3, 28, [30, 40, 50]))

    def test_other_ub_type_in_another_reference_is_labelled_too(self):
        ref, other = self.beds([('ref+XPOS[B:45]', SEQ90), ('other+XPOS[P:45]', SEQ90)])
        self.assertEqual([r[1:4] for r in read_bed(other['xna_bed'])], [['45', '46', 'B']])


class SplitBam(unittest.TestCase):
    """split_bam_by_reference: one BAM per reference, only its own reads."""

    def test_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            header = {'HD': {'VN': '1.6', 'SO': 'coordinate'},
                      'SQ': [{'SN': 'r1+XPOS[B:45]', 'LN': 90}, {'SN': 'r2+XPOS[B:45]', 'LN': 90}]}
            bam = os.path.join(tmp, 'in.bam')
            with pysam.AlignmentFile(bam, 'wb', header=header) as out:
                for name, ref in (('a', 0), ('b', 0), ('c', 1)):
                    read = pysam.AlignedSegment(out.header)
                    read.query_name, read.reference_id, read.reference_start = name, ref, 0
                    read.query_sequence, read.cigarstring = 'A' * 10, '10M'
                    read.query_qualities = pysam.qualitystring_to_array('I' * 10)
                    out.write(read)
            pysam.index(bam)
            split = split_bam_by_reference(
                bam, [('r1+XPOS[B:45]', 'r1'), ('r2+XPOS[B:45]', 'r2'), ('r3', 'r3')], tmp)
            self.assertEqual({ref: n for ref, (_, n) in split.items()},
                             {'r1+XPOS[B:45]': 2, 'r2+XPOS[B:45]': 1, 'r3': 0})
            with pysam.AlignmentFile(split['r1+XPOS[B:45]'][0]) as handle:
                self.assertEqual(sorted(r.query_name for r in handle), ['a', 'b'])


if __name__ == '__main__':
    unittest.main()
