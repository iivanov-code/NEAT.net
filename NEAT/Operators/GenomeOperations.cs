using System;
using System.Collections.Generic;
using System.Linq;
using NEAT.Net.Abstrations;
using NEAT.Net.Abstrations.Enums;
using NEAT.Net.Abstrations.Interfaces;
using NEAT.Net.Models;
using ActivationTypes = ANN.Net.Abstractions.Enums.ActivationTypes;

namespace NEAT.Net.Operators
{
    /// <summary>
    /// Building blocks shared by the genome and the mutation and crossover operators
    /// </summary>
    internal static class GenomeOperations
    {
        /// <summary>
        /// Lines up the genes of two genomes by innovation number. Genes of one genome that fall inside the innovation
        /// range of the other are disjoint, genes beyond the other genome's highest innovation are excess
        /// </summary>
        public static IEnumerable<GeneCompareType<TValue>> AlignGenes<TValue>(IDictionary<uint, TValue> first, IDictionary<uint, TValue> second)
            where TValue : class, IHistoricalMarking
        {
            uint[] firstKeys = SortedKeys(first), secondKeys = SortedKeys(second);
            var genes = new List<GeneCompareType<TValue>>(Math.Max(firstKeys.Length, secondKeys.Length));
            Merge(firstKeys, secondKeys, (innovation, type, inFirst, inSecond) => genes.Add(new GeneCompareType<TValue>
            {
                First = inFirst ? first[innovation] : null,
                Second = inSecond ? second[innovation] : null,
                GeneType = type
            }));

            return genes;
        }

        /// <summary>
        /// The innovation numbers of the genes in ascending order
        /// </summary>
        public static uint[] SortedKeys<TValue>(IDictionary<uint, TValue> genes)
        {
            var keys = new uint[genes.Count];
            genes.Keys.CopyTo(keys, 0);
            Array.Sort(keys);
            return keys;
        }

        /// <summary>
        /// Visits the innovations of both genomes in ascending order, as one sorted merge of the two key lists: matching
        /// when both have it, otherwise excess beyond the other genome's highest innovation and disjoint within it
        /// </summary>
        public static void Merge(uint[] firstKeys, uint[] secondKeys, Action<uint, GeneType, bool, bool> visit)
        {
            long firstMax = firstKeys.Length > 0 ? firstKeys[^1] : -1;
            long secondMax = secondKeys.Length > 0 ? secondKeys[^1] : -1;
            int i = 0, j = 0;
            while (i < firstKeys.Length || j < secondKeys.Length)
            {
                if (j == secondKeys.Length || (i < firstKeys.Length && firstKeys[i] < secondKeys[j]))
                {
                    uint innovation = firstKeys[i++];
                    visit(innovation, innovation > secondMax ? GeneType.Excess : GeneType.Disjoint, true, false);
                }
                else if (i == firstKeys.Length || secondKeys[j] < firstKeys[i])
                {
                    uint innovation = secondKeys[j++];
                    visit(innovation, innovation > firstMax ? GeneType.Excess : GeneType.Disjoint, false, true);
                }
                else
                {
                    visit(firstKeys[i], GeneType.Matching, true, true);
                    i++;
                    j++;
                }
            }
        }

        /// <summary>
        /// The fitter parent first; equally fit parents in random order
        /// </summary>
        public static (IGenome Fitter, IGenome Weaker) OrderParents(IGenome first, IGenome second, Random random)
        {
            int comparison = first.Fitness.CompareTo(second.Fitness);
            return comparison > 0 || (comparison == 0 && random.GetRandomBool()) ? (first, second) : (second, first);
        }

        /// <summary>
        /// Copies a connection gene of any genome and points it to the nodes of <paramref name="target"/>
        /// </summary>
        public static IConnectionGene CopyConnection(IGenome target, IConnectionGene connection)
        {
            IConnectionGene copy = connection.Clone();
            copy.Input = target.Nodes[connection.Input.Innovation];
            copy.Output = target.Nodes[connection.Output.Innovation];
            return copy;
        }

        /// <summary>
        /// Whether a path leads from one node to the other through enabled or disabled connections
        /// </summary>
        public static bool IsReachable(IGenome genome, uint from, uint to)
        {
            ILookup<uint, uint> successors = genome.Connections.Values.ToLookup(x => x.Input.Innovation, x => x.Output.Innovation);
            var visited = new HashSet<uint> { from };
            var stack = new Stack<uint>();
            stack.Push(from);

            while (stack.Count > 0)
            {
                uint node = stack.Pop();
                if (node == to) return true;

                foreach (uint next in successors[node].Where(x => !visited.Contains(x)))
                {
                    visited.Add(next);
                    stack.Push(next);
                }
            }

            return false;
        }

        public static float RandomWeight(NeatSettings settings, Random random)
        {
            return random.NextFloat(-settings.InitialWeightRange, settings.InitialWeightRange);
        }

        /// <summary>
        /// Random activation of the list; a list with one entry draws no random number, so runs with a single
        /// activation follow the same random sequence as before activations were part of genes
        /// </summary>
        public static ActivationTypes PickActivation(IList<ActivationTypes> activations, Random random)
        {
            return activations.Count == 1 ? activations[0] : activations[random.Next(activations.Count)];
        }

        public static bool CanBeSource(INodeGene node) => node.Type != NodeType.Output;

        public static bool CanBeTarget(INodeGene node) => node.Type == NodeType.Hidden || node.Type == NodeType.Output;
    }
}
